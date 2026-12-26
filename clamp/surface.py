"""Closest points on a triangle mesh in float64, with a reproducible choice among faces that are equally close."""

import numpy as np
import torch
import warp as wp


@wp.func
def _closest_weights(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    """Barycentric weights of the point of triangle abc that is closest to p (Ericson, Real-Time Collision Detection)."""
    zero, one = wp.float64(0.0), wp.float64(1.0)
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = wp.dot(ab, ap), wp.dot(ac, ap)
    if d1 <= zero and d2 <= zero:
        return wp.vec3d(one, zero, zero)
    bp = p - b
    d3, d4 = wp.dot(ab, bp), wp.dot(ac, bp)
    if d3 >= zero and d4 <= d3:
        return wp.vec3d(zero, one, zero)
    cp = p - c
    d5, d6 = wp.dot(ab, cp), wp.dot(ac, cp)
    if d6 >= zero and d5 <= d6:
        return wp.vec3d(zero, zero, one)
    vc = d1 * d4 - d3 * d2
    if vc <= zero and d1 >= zero and d3 <= zero and d1 != d3:
        v = d1 / (d1 - d3)
        return wp.vec3d(one - v, v, zero)
    vb = d5 * d2 - d1 * d6
    if vb <= zero and d2 >= zero and d6 <= zero and d2 != d6:
        v = d2 / (d2 - d6)
        return wp.vec3d(one - v, zero, v)
    va = d3 * d6 - d5 * d4
    e, f = d4 - d3, d5 - d6
    if va <= zero and e >= zero and f >= zero and e + f > zero:
        v = e / (e + f)
        return wp.vec3d(zero, one - v, v)
    s = va + vb + vc
    if s == zero:
        return wp.vec3d(one, zero, zero)
    return wp.vec3d(one - vb / s - vc / s, vb / s, vc / s)


@wp.func
def _face_distance(V: wp.array(dtype=wp.vec3d), F: wp.array2d(dtype=wp.int32), f: wp.int32, p: wp.vec3d):
    a, b, c = V[F[f, 0]], V[F[f, 1]], V[F[f, 2]]
    w = _closest_weights(p, a, b, c)
    return wp.length(p - (w[0] * a + w[1] * b + w[2] * c))


@wp.kernel
def _project(
    mesh: wp.uint64,
    V: wp.array(dtype=wp.vec3d),
    F: wp.array2d(dtype=wp.int32),
    vertex: wp.array(dtype=wp.int32),
    start: wp.array(dtype=wp.int32),
    ring: wp.array(dtype=wp.int32),
    x: wp.array(dtype=wp.vec3d),
    band: wp.float64,
    face: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.vec3d),
):
    i = wp.tid()
    p = x[i]
    q = wp.mesh_query_point_no_sign(mesh, wp.vec3(wp.float32(p[0]), wp.float32(p[1]), wp.float32(p[2])), 1.0e6)
    best = int(q.face)
    d = _face_distance(V, F, best, p)
    for _ in range(16):  # move to neighbouring faces as long as one is closer; equal distances: the lowest face number
        current = int(best)
        for k in range(3):
            v = vertex[F[current, k]]
            for j in range(start[v], start[v + 1]):
                f = ring[j]
                if f != current:
                    e = _face_distance(V, F, f, p)
                    if e < d or (e == d and f < best):
                        best = f
                        d = e
        if best == current:
            break
    if band > wp.float64(0.0):
        current = int(best)
        for k in range(3):
            v = vertex[F[current, k]]
            for j in range(start[v], start[v + 1]):
                f = ring[j]
                if f < best and _face_distance(V, F, f, p) <= d + band:
                    best = f
    face[i] = best
    weights[i] = _closest_weights(p, V[F[best, 0]], V[F[best, 1]], V[F[best, 2]])


class Surface:
    """Mesh whose vertices can move. The point-to-plane distance depends on the face that is reported for a point, and at an
    edge the two faces are equally close. The search therefore ends with an exact comparison of the neighbouring faces."""

    def __init__(self, V, F, device):
        self.device = str(device)
        self.V = torch.as_tensor(V, dtype=torch.float64, device=device)
        self.F = torch.as_tensor(F.astype(np.int32), device=device)
        # faces around every vertex; vertices at the same position count as one
        _, vertex = np.unique(np.round(V / 1e-6).astype(np.int64), axis=0, return_inverse=True)
        vertex = vertex.ravel()
        corner = vertex[F].ravel()
        order = np.argsort(corner, kind="stable")
        start = np.r_[0, np.cumsum(np.bincount(corner, minlength=vertex.max() + 1))]
        ring = np.repeat(np.arange(len(F)), 3)[order]
        self.adjacency = [wp.array(a.astype(np.int32), dtype=wp.int32, device=self.device) for a in (vertex, start, ring)]
        points = wp.array(V.astype(np.float32), dtype=wp.vec3, device=self.device)
        self.mesh = wp.Mesh(points, wp.array(F.astype(np.int32).ravel(), dtype=wp.int32, device=self.device))

    def move(self, V):
        self.V = V.contiguous()
        wp.copy(self.mesh.points, wp.from_torch(self.V.float().contiguous(), dtype=wp.vec3))
        self.mesh.refit()

    def __call__(self, X, band=0.0):
        """X (N, 3) -> dict: face, weights, point, normal, dist (to the surface), plane (signed distance to the plane of the
        face). band: faces that are closer than this to the minimum count as equally close."""
        X = X.contiguous()
        face = torch.empty(len(X), dtype=torch.int32, device=X.device)
        weights = torch.empty(len(X), 3, dtype=torch.float64, device=X.device)
        inputs = [self.mesh.id, wp.from_torch(self.V, dtype=wp.vec3d), wp.from_torch(self.F), *self.adjacency]
        inputs += [wp.from_torch(X, dtype=wp.vec3d), wp.float64(band)]
        outputs = [wp.from_torch(face), wp.from_torch(weights, dtype=wp.vec3d)]
        wp.launch(_project, dim=len(X), inputs=inputs, outputs=outputs, device=self.device)
        wp.synchronize_device(self.device)
        corners = self.V[self.F[face.long()].long()]
        point = (weights[:, :, None] * corners).sum(1)
        normal = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normal = normal / normal.norm(dim=1, keepdim=True)  # NaN for a face without area
        e = X - point
        dist, plane = e.norm(dim=1), (e * normal).sum(1)
        return dict(face=face.long(), weights=weights, point=point, normal=normal, dist=dist, plane=plane)
