"""Soft penetration penalty: L_pen = 1/8 * sum over the 8 deepest check points of max(0, -(s_k + a_k))."""

import torch

from .geometry import apply_warp


class PenetrationPenalty:
    def __init__(self, contact, k=8):
        self.contact, self.k = contact, k

    def _deepest(self, excess, cell):
        """Keep the deepest point of every cell and return the indices of the k deepest of those."""
        i = cell[None].expand(len(excess), -1)
        top = torch.full((len(excess), int(cell.max()) + 1), -9.0, dtype=excess.dtype, device=excess.device)
        top = top.scatter_reduce(1, i, excess, "amax")
        return torch.where(excess >= top.gather(1, i), excess, -9.0).topk(self.k, 1).indices

    def __call__(self, R, t, c, w):
        """-> penalty (b,) and the largest excess depth over the candidate points (b,), both in mm.

        The selected points are constants; the gradient flows to R, t and c through the first-order change of the
        signed distance at them."""
        K, D = self.contact, self.contact.deformation
        with torch.no_grad():
            p, f = K.distances(R, t, c, w)
            i, j = self._deepest(-p, K.part_cell), self._deepest(-f, K.fixture_cell)
        Rm, tm = K.to_mesh(R, t)

        Y = K.place(K.part_points[i], K.part_basis[i], Rm, tm, c)
        s, g = K.fixture_distance(Y.detach(), w, grad=True)
        a = s + ((Y - Y.detach()) * g).sum(-1) + K.part_tol[i]

        p_ = (apply_warp(K.fixture_points[j], w) - tm[:, None]) @ Rm
        with torch.no_grad():
            q = D.undo(p_, c)
            s, g = K.part_sd(q, 2.0)
            g, B = D.pullback(q, c, g)
        v = p_ - B @ D.coefficients_mesh(c)
        b = s + ((v - v.detach()) * g).sum(-1) + K.fixture_tol[j]

        loss = -torch.cat([a, b], 1).topk(self.k, 1, largest=False).values.clamp(max=0).sum(1) / self.k
        return loss, torch.maximum(-p.amin(1), -f.amin(1))
