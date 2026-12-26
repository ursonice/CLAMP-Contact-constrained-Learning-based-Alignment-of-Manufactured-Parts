"""Displacement field w(x; c) = sum_d e_d [B(x) c_d] and its inverse, for the displacement directions of a part.

``c`` holds one block of K coefficients per direction, in the order of ``directions`` (network-frame axes).
"""

import torch

from .bspline import BSplineGrid
from .config import AXES


class Deformation:
    def __init__(self, grid, directions):
        self.grid = BSplineGrid(**grid)
        self.directions = tuple(directions)
        self.K = self.grid.size
        # A purely vertical field does not move points in the plane, so its inverse is exact after one step.
        self.inverse_steps = 0 if self.directions == (2,) else 4

    def coefficients(self, c):
        """c (..., D K) -> (..., K, 3), columns in the network frame, zero for directions that are not used."""
        blocks = dict(zip(self.directions, c.unflatten(-1, (len(self.directions), self.K)).unbind(-2)))
        zero = torch.zeros_like(c[..., : self.K])
        return torch.stack([blocks.get(d, zero) for d in range(3)], -1)

    def coefficients_mesh(self, c):
        """As :meth:`coefficients`, with the columns in the mesh frame."""
        x, y, z = self.coefficients(c).unbind(-1)
        return torch.stack([x, z, -y], -1)

    def basis(self, x):
        """Basis at network-frame points."""
        return self.grid.basis(x @ torch.as_tensor(AXES, dtype=x.dtype, device=x.device))

    # The methods below work in the mesh frame.

    def apply(self, P, B, c):
        return P + B @ self.coefficients_mesh(c)

    def undo(self, p, c):
        """Solve q + w(q) = p for q by fixed-point iteration. The gradient of w is below 0.1, so each step
        reduces the error by more than a factor of ten."""
        C = self.coefficients_mesh(c)
        q = p - self.grid.evaluate(p, C)
        for _ in range(self.inverse_steps):
            q = p - self.grid.evaluate(q, C)
        return q

    def pullback(self, q, c, g):
        """Gradient g with respect to q = undo(p) -> gradient (I + dw/dq)^-T g with respect to p, and the basis at q."""
        C = self.coefficients_mesh(c)
        B, Bx, Bz = self.grid.basis(q, derivatives=True)
        dx, dz = Bx @ C, Bz @ C  # w depends on x and z only, so the system reduces to 2 x 2
        gy = g[..., 1]
        rx, rz = g[..., 0] - dx[..., 1] * gy, g[..., 2] - dz[..., 1] * gy
        a, b, d, e = 1 + dx[..., 0], dx[..., 2], dz[..., 0], 1 + dz[..., 2]
        det = a * e - b * d
        return torch.stack([(e * rx - b * rz) / det, gy, (a * rz - d * rx) / det], -1), B
