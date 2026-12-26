"""Tensor-product cubic B-spline deformation field on a regular grid in the fixture plane.

All functions take mesh-frame coordinates: the grid spans ``x`` and ``z``, the height ``y`` is not used.
The same scalar basis is used for every displacement direction.
"""

import torch


def _weights(t):
    return (
        (1 - t) ** 3 / 6,
        (3 * t**3 - 6 * t**2 + 4) / 6,
        (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6,
        t**3 / 6,
    )


def _derivatives(t):
    return (-((1 - t) ** 2) / 2, (3 * t**2 - 4 * t) / 2, (-3 * t**2 + 2 * t + 1) / 2, t**2 / 2)


class BSplineGrid:
    def __init__(self, h, x0, z0, nx, nz):
        self.h, self.x0, self.z0, self.nx, self.nz = h, x0, z0, nx, nz
        self.size = nx * nz

    def _locate(self, P):
        gx, gz = (P[..., 0] - self.x0) / self.h, (P[..., 2] - self.z0) / self.h
        ix, iz = gx.floor(), gz.floor()
        return gx - ix, gz - iz, ix.long(), iz.long()

    def _index(self, ix, iz, a, b):
        return (ix - 1 + a).clamp(0, self.nx - 1) * self.nz + (iz - 1 + b).clamp(0, self.nz - 1)

    def basis(self, P, derivatives=False):
        """P (..., 3) -> B (..., K), and optionally dB/dx, dB/dz."""
        tx, tz, ix, iz = self._locate(P)
        wx, wz = _weights(tx), _weights(tz)
        out = [torch.zeros(*tx.shape, self.size, dtype=P.dtype, device=P.device) for _ in range(3 if derivatives else 1)]
        if derivatives:
            dx, dz = _derivatives(tx), _derivatives(tz)
        for a in range(4):
            for b in range(4):
                i = self._index(ix, iz, a, b)[..., None]
                out[0].scatter_add_(-1, i, (wx[a] * wz[b])[..., None])
                if derivatives:
                    out[1].scatter_add_(-1, i, (dx[a] * wz[b] / self.h)[..., None])
                    out[2].scatter_add_(-1, i, (wx[a] * dz[b] / self.h)[..., None])
        return out if derivatives else out[0]

    def evaluate(self, P, C):
        """Field values at P (b, N, 3) for coefficients C (b, K, m) -> (b, N, m), without building the full basis."""
        tx, tz, ix, iz = self._locate(P)
        wx, wz = _weights(tx), _weights(tz)
        out = torch.zeros(*tx.shape, C.shape[-1], dtype=P.dtype, device=P.device)
        for a in range(4):
            for b in range(4):
                i = self._index(ix, iz, a, b)
                out += (wx[a] * wz[b])[..., None] * C.gather(1, i[..., None].expand(-1, -1, C.shape[-1]))
        return out
