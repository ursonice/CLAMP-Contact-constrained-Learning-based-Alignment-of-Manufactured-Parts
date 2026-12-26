"""Surface-wide certification: shows that no point of the part surface, including the areas between check points,
exceeds the penetration tolerance by more than eps.

The signed distance is 1-Lipschitz and the local stretch of the deformation is at most L. For a triangle with centre m
and radius r, s(m) + a >= L r - eps therefore bounds the excess depth everywhere in it, where a = max(floor, overlap(m) - r)
is a lower bound of the tolerance inside the triangle. Triangles that fail the test are split into four and tested again.
"""

import torch

from .config import CHECK_EPS, CONTACT_FLOOR
from .geometry import WARP_TERMS, fixture_warp


def _split(T):
    a, b, c = T.unbind(1)
    d, e, f = (a + b) / 2, (b + c) / 2, (c + a) / 2
    return torch.cat([torch.stack(q, 1) for q in ((a, d, f), (d, b, e), (f, e, c), (d, e, f))])


def _centre_radius(T):
    m = T.mean(1)
    return m, (T - m[:, None]).norm(dim=2).amax(1)


def _stretch(k):
    """Largest singular value of I + e g' with g perpendicular to e and |g| <= k (shear along one axis)"""
    return (k + (k * k + 4) ** 0.5) / 2


class SurfaceCertifier:
    RANGE = 4.0  # mm, only triangles this close to the fixture in the design pose are tested; see in_range

    def __init__(self, contact, floor=CONTACT_FLOOR, eps=CHECK_EPS, depth=14, max_triangles=3_000_000):
        self.contact, self.floor, self.eps = contact, floor, eps
        self.depth, self.max_triangles = depth, max_triangles
        V, F = contact._t(contact.part_vertices), torch.as_tensor(contact.part_faces, dtype=torch.long, device=contact.device)
        T = V[F]
        while True:  # split to a radius of at most 1 mm
            m, r = _centre_radius(T)
            large = r > 1.0
            if not large.any():
                break
            T = torch.cat([T[~large], _split(T[large])])
        self.triangles = T[contact.fixture_sd(m, self.RANGE + 4.0)[0] < self.RANGE + r]
        self.vertices = V[::5]
        self.vertex_basis = contact.deformation.grid.basis(self.vertices)
        x = V.abs().amax(0) + 5
        self.extent = x[0].item() / 100, x[2].item() / 100

    def _lipschitz(self, c, w):
        """Upper bound of the stretch: the derivative of a cubic B-spline is a convex combination of the differences of
        neighbouring coefficients / h, and the fixture deflection is bounded term by term."""
        D = self.contact.deformation
        k = 0.0
        for q in c.view(len(D.directions), D.grid.nx, D.grid.nz):
            k += ((q[1:] - q[:-1]).abs().max() ** 2 + (q[:, 1:] - q[:, :-1]).abs().max() ** 2).item()
        k = k**0.5 / D.grid.h
        L = _stretch(k) if D.directions == (2,) else 1 + k
        U, V = self.extent
        fx = sum(abs(w[n].item()) * i * U ** (i - 1) * V**j for n, (i, j) in enumerate(WARP_TERMS) if i) / 100
        fz = sum(abs(w[n].item()) * j * U**i * V ** (j - 1) for n, (i, j) in enumerate(WARP_TERMS) if j) / 100
        return L * _stretch((fx**2 + fz**2) ** 0.5)

    @torch.no_grad()
    def certify(self, R, t, c, w):
        """R (3, 3), t (3,), c (D K,), w (10,) of one sample -> bool"""
        K = self.contact
        R, t = K.to_mesh(R, t)
        C = K.deformation.coefficients_mesh(c)
        L = self._lipschitz(c, w)
        T = self.triangles
        for _ in range(self.depth):
            m, r = _centre_radius(T)
            u = torch.cat([K.deformation.grid.basis(p) @ C for p in m.split(200000)])
            Y = (m + u) @ R.T + t
            Y[:, 1] -= fixture_warp(Y[None, :, 0], Y[None, :, 2], w[None])[0]
            s = K.fixture_sd(Y, 6.0)[0]
            overlap = -K.fixture_sd(m, 6.0)[0]
            T = T[s + (overlap - r).clamp_min(self.floor) < L * r - self.eps]
            if len(T) == 0:
                return True
            if len(T) > self.max_triangles:
                return False
            T = _split(T)
        return False

    def __call__(self, R, t, c, w):
        return torch.tensor([self.certify(*a) for a in zip(R, t, c, w)], dtype=torch.bool, device=R.device)

    @torch.no_grad()
    def in_range(self, R, t, c):
        """The certificate covers the whole surface only if no part point moved further than RANGE from the design pose."""
        R, t = self.contact.to_mesh(R, t)
        Y = self.contact.place(self.vertices, self.vertex_basis, R, t, c)
        return (Y - self.vertices).norm(dim=-1).amax(1) < self.RANGE
