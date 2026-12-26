"""Pose-bend solver: keypoint targets and precisions -> rigid pose (R, t) and deformation coefficients c.

The unknowns are standardised with the mean and covariance of the training labels into a state z with prior N(0, I):

    delta = mu + U z = (rotation about the part centre * radius, translation of the centre, c)
    R = exp(omega) R0,   y(x) = R [x + w(x; c)] + t

Everything is in the network frame (z = height) and in float64.
"""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .deformation import Deformation

PRIOR_KEYS = ("R0", "m0", "mu", "U", "ctr")


def exp_so3(w):
    a = (w**2).sum(-1, keepdim=True).add(1e-24).sqrt()[..., None]
    K = skew(w)
    return torch.eye(3, dtype=w.dtype, device=w.device) + (torch.sin(a) / a) * K + ((1 - torch.cos(a)) / a**2) * K @ K


def skew(w):
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).unflatten(-1, (3, 3))


def rotation_jacobian(a):
    """d(omega x a)/d(omega) = -[a]_x"""
    return -skew(a)


def fit_prior(part, R, t, c, floor=0.02):
    """Prior of the state from training labels (numpy). ``floor`` (mm) is the standard deviation given to deformation
    modes that the labels do not contain. Modes equivalent to a rigid motion are left to R and t."""
    C = part.cad_points
    ctr, nc = C.mean(0), part.n_coef
    R, t, c = (np.asarray(v, float) for v in (R, t, c))
    assert c.shape[1] == nc, f"expected {nc} deformation coefficients, got {c.shape[1]}"
    radius = part_radius(C)

    P, _, Q = np.linalg.svd(R.mean(0))
    R0 = P @ np.diag([1, 1, np.linalg.det(P @ Q)]) @ Q
    m = R @ ctr + t
    m0 = m.mean(0)
    x = np.concatenate([Rotation.from_matrix(R @ R0.T).as_rotvec() * radius, m - m0, c], 1)

    # Displacement fields of the six infinitesimal rigid motions, expressed with the available spline directions.
    D = Deformation(part.grid, part.cfg.directions)
    B = D.basis(torch.from_numpy(C)).numpy()
    X = C - ctr
    rigid = np.zeros((len(C), 3, 6))
    rigid[:, range(3), range(3)] = 1
    rigid[:, 0, 4], rigid[:, 0, 5] = X[:, 2], -X[:, 1]
    rigid[:, 1, 3], rigid[:, 1, 5] = -X[:, 2], X[:, 0]
    rigid[:, 2, 3], rigid[:, 2, 4] = X[:, 1], -X[:, 0]
    rigid = rigid[:, list(D.directions)]
    rigid = rigid[:, :, np.abs(rigid).max((0, 1)) > 0]
    G = np.concatenate([np.linalg.lstsq(B, rigid[:, a], rcond=None)[0] for a in range(rigid.shape[1])])
    q = np.linalg.qr(G)[0]
    free = np.eye(6 + nc)
    free[6:, 6:] -= q @ q.T

    S = np.cov(x.T)
    w, V = np.linalg.eigh(S)
    S = V @ np.diag(np.maximum(w, 0)) @ V.T + floor**2 * free
    w, V = np.linalg.eigh((S + S.T) / 2)
    keep = w > (floor / 10) ** 2
    return dict(R0=R0, m0=m0, mu=x.mean(0), U=V[:, keep] * np.sqrt(w[keep]), ctr=ctr)


def part_radius(C):
    return float(np.sqrt(((C - C.mean(0)) ** 2).sum(1).mean()))


class PoseBend(torch.nn.Module):
    def __init__(self, part, prior):
        super().__init__()
        self.deformation = Deformation(part.grid, part.cfg.directions)
        self.radius = part_radius(part.cad_points)
        for k in PRIOR_KEYS:
            self.register_buffer(k, torch.as_tensor(prior[k], dtype=torch.float64).clone())
        self.dim = self.U.shape[1]

    def basis(self, x):
        return self.deformation.basis(x)

    def decode(self, z):
        """State z (..., dim) -> R, t, c"""
        d = self.mu + z @ self.U.T
        R = exp_so3(d[..., :3] / self.radius) @ self.R0
        return R, self.m0 + d[..., 3:6] - (R @ self.ctr), d[..., 6:]

    def place(self, x, B, R, t, c):
        """Design points x (N, 3) or (b, N, 3) with basis B -> placed points (b, N, 3)"""
        return (x + B @ self.deformation.coefficients(c)) @ R.transpose(-1, -2) + t[..., None, :]

    def coefficient_columns(self, R, B):
        """dy/dc (b, N, 3, D K)"""
        return torch.cat([R[:, None, :, a : a + 1] * B[..., None, :] for a in self.deformation.directions], -1)

    def solve(self, x, B, target, W, iters=3):
        """min_z 1/2 sum_i |y_i(z) - target_i|^2_{W_i} + 1/2 |z|^2 by Gauss-Newton from z = 0. Differentiable.

        x (N, 3), B (N, K), target (b, N, 3), W (b, N, 3, 3) -> z (b, dim)"""
        target, W = target.double(), W.double()
        z = torch.zeros(len(target), self.dim, dtype=torch.float64, device=x.device)
        eye = torch.eye(3, dtype=torch.float64, device=x.device)
        for _ in range(iters):
            R, t, c = self.decode(z)
            y = self.place(x, B, R, t, c)
            arm = y - (R @ self.ctr + t)[:, None]
            J = [rotation_jacobian(arm) / self.radius, eye.expand(*arm.shape[:2], 3, 3), self.coefficient_columns(R, B[None])]
            J = torch.cat(J, -1) @ self.U
            WJ = W @ J
            H = torch.einsum("bnij,bnik->bjk", J, WJ) + torch.eye(self.dim, dtype=torch.float64, device=x.device)
            r = torch.einsum("bnij,bni->bj", WJ, target - y) - z
            z = z + torch.linalg.solve(H, r[..., None])[..., 0]
        return z
