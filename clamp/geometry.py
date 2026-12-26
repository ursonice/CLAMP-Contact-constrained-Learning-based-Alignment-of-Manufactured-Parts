"""Triangle meshes, signed distances (NVIDIA Warp) and the measured fixture deflection. Everything is in the mesh frame."""

import numpy as np
import torch
import torch.nn.functional as F
import warp as wp

wp.config.quiet = True
wp.init()

# Directions of the rays whose majority vote decides whether a point is inside a mesh.
_RAYS = np.random.default_rng(0).normal(size=(7, 3))
_RAYS /= np.linalg.norm(_RAYS, axis=1, keepdims=True)


def weld(V, T, tol=1e-6):
    """Merge duplicate vertices and drop degenerate triangles."""
    _, first, inverse = np.unique(np.round(V / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    T = inverse.ravel()[T]
    return V[first], T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]


def sample_surface(V, T, density, seed):
    """Random surface points with ``density`` points per mm^2."""
    rng = np.random.default_rng(seed)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    k = np.repeat(np.arange(len(T)), rng.poisson(area * density))
    u, v = rng.random(len(k)), rng.random(len(k))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[k] + u[:, None] * (b[k] - a[k]) + v[:, None] * (c[k] - a[k])


@wp.kernel
def _signed_distance(
    mesh: wp.uint64,
    rays: wp.array(dtype=wp.vec3),
    vote_below: float,
    x: wp.array(dtype=wp.vec3),
    far: float,
    dist: wp.array(dtype=float),
    grad: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    p = x[i]
    q = wp.mesh_query_point_sign_normal(mesh, p, far)
    if not q.result:
        dist[i] = far
        grad[i] = wp.vec3(0.0, 1.0, 0.0)
        return
    y = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    d = wp.length(p - y)
    n = wp.mesh_eval_face_normal(mesh, q.face)
    sign = q.sign
    if q.sign < 0.0 or d < vote_below:  # the normal-based sign is occasionally wrong: confirm it with rays
        v = int(0)
        for k in range(7):
            v += wp.mesh_query_ray_count_intersections(mesh, p, rays[k]) % 2
        sign = 1.0
        if v > 3:
            sign = -1.0
    dist[i] = sign * d
    if d > 1.0e-3:
        grad[i] = sign * (p - y) / d
    else:
        grad[i] = n


@wp.kernel
def _closest_face(
    mesh: wp.uint64,
    rays: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=wp.vec3),
    far: float,
    face: wp.array(dtype=int),
    uv: wp.array(dtype=wp.vec2),
    sign: wp.array(dtype=float),
):
    i = wp.tid()
    p = x[i]
    q = wp.mesh_query_point_sign_normal(mesh, p, far)
    face[i] = -1
    sign[i] = 1.0
    if not q.result:
        return
    face[i] = q.face
    uv[i] = wp.vec2(q.u, q.v)
    if q.sign < 0.0:
        v = int(0)
        for k in range(7):
            v += wp.mesh_query_ray_count_intersections(mesh, p, rays[k]) % 2
        if v > 3:
            sign[i] = -1.0


class SignedDistance:
    """Signed distance to a closed mesh; negative inside."""

    def __init__(self, V, T, device):
        self.device = str(device)
        self.mesh = wp.Mesh(
            wp.array(V.astype(np.float32), dtype=wp.vec3, device=self.device),
            wp.array(T.astype(np.int32).ravel(), dtype=wp.int32, device=self.device),
        )
        self.rays = wp.array(_RAYS.astype(np.float32), dtype=wp.vec3, device=self.device)
        self.V = torch.as_tensor(V, dtype=torch.float64, device=device)
        self.T = torch.as_tensor(T, dtype=torch.long, device=device)
        a, b, c = (self.V[self.T[:, k]] for k in range(3))
        self.normals = F.normalize(torch.linalg.cross(b - a, c - a), dim=1)

    def __call__(self, X, far=3.0, vote=True):
        """X (..., 3) -> signed distance and its gradient, both evaluated in float32.

        vote: confirm the sign with rays for every point closer than 1 mm, not only for points reported inside."""
        x = X.reshape(-1, 3).float().contiguous()
        d = torch.empty(len(x), device=x.device)
        g = torch.empty(len(x), 3, device=x.device)
        inputs = [self.mesh.id, self.rays, 1.0 if vote else 0.0, wp.from_torch(x, dtype=wp.vec3), float(far)]
        inputs += [wp.from_torch(d), wp.from_torch(g, dtype=wp.vec3)]
        wp.launch(_signed_distance, dim=len(x), inputs=inputs, device=self.device)
        wp.synchronize_device(self.device)
        return d.view(X.shape[:-1]).double(), g.view(X.shape).double()

    def precise(self, X, far=3.0):
        """As ``__call__``, but the distance is recomputed in float64 from the vertices of the closest face."""
        x = X.reshape(-1, 3)
        q = x.float().contiguous()
        n = len(q)
        face = torch.empty(n, dtype=torch.int32, device=x.device)
        uv = torch.zeros(n, 2, device=x.device)
        sign = torch.empty(n, device=x.device)
        inputs = [self.mesh.id, self.rays, wp.from_torch(q, dtype=wp.vec3), float(far)]
        inputs += [wp.from_torch(face), wp.from_torch(uv, dtype=wp.vec2), wp.from_torch(sign)]
        wp.launch(_closest_face, dim=n, inputs=inputs, device=self.device)
        wp.synchronize_device(self.device)
        i = face.long().clamp_min(0)
        u, v, sign = uv[:, :1].double(), uv[:, 1:].double(), sign.double()
        y = u * self.V[self.T[i, 0]] + v * self.V[self.T[i, 1]] + (1 - u - v) * self.V[self.T[i, 2]]
        e = x - y
        d = e.norm(dim=1)
        g = torch.where((d > 1e-4)[:, None], sign[:, None] * e / d.clamp_min(1e-12)[:, None], self.normals[i])
        d = torch.where(face >= 0, sign * d, torch.full_like(d, far))
        return d.view(X.shape[:-1]), g.view(X.shape)


# The fixture plate can deflect slightly. Its height change is a cubic polynomial of the plane coordinates
# with 10 coefficients w; w = 0 is the flat CAD fixture used for the synthetic data.
WARP_TERMS = [(i, j) for i in range(4) for j in range(4 - i)]


def fixture_warp(x, z, w, grad=False):
    """w (b, 10), x and z (b, N) -> height change f (b, N), and optionally df/dx, df/dz."""
    u, v = x / 100, z / 100
    f = sum(w[:, k, None] * u**i * v**j for k, (i, j) in enumerate(WARP_TERMS))
    if not grad:
        return f
    fx = sum(w[:, k, None] * i * u ** (i - 1) * v**j for k, (i, j) in enumerate(WARP_TERMS) if i) / 100
    fz = sum(w[:, k, None] * j * u**i * v ** (j - 1) for k, (i, j) in enumerate(WARP_TERMS) if j) / 100
    return f, fx, fz


def unwarp(Y, w):
    """Move points (b, N, 3) so that the deflected fixture becomes the flat CAD fixture."""
    f = fixture_warp(Y[..., 0], Y[..., 2], w)
    return torch.stack([Y[..., 0], Y[..., 1] - f, Y[..., 2]], -1)


def apply_warp(Y, w):
    """Inverse of :func:`unwarp`: move points of the flat fixture onto the deflected one."""
    f = fixture_warp(Y[..., 0], Y[..., 2], w)
    return torch.stack([Y[..., 0], Y[..., 1] + f, Y[..., 2]], -1)


def warp_gradient(Y, g, w):
    """Chain rule for :func:`unwarp`: gradient g at the unwarped points -> gradient at Y."""
    _, fx, fz = fixture_warp(Y[..., 0], Y[..., 2], w, True)
    return torch.stack([g[..., 0] - fx * g[..., 1], g[..., 1], g[..., 2] - fz * g[..., 1]], -1)
