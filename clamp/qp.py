"""Batched quadratic programs with many inequality constraints of which few are active.

    min_x 1/2 x'Hx + g'x   s.t.  A x >= b

The active-set solver adds violated constraints and solves the small remaining problem exactly as a non-negative
least-squares problem on the CPU. Samples without a feasible point, or that do not finish, fall back to a batched
interior-point method on the elastic problem (sum of violations with weight rho).
"""

import numpy as np
import torch
from scipy.optimize import nnls


def eigh(A):
    """torch.linalg.eigh that retries on the CPU in the rare case that the GPU routine does not converge."""
    try:
        return torch.linalg.eigh(A)
    except torch.linalg.LinAlgError:
        e, V = torch.linalg.eigh(torch.nan_to_num(A.detach().cpu(), nan=0.0, posinf=0.0, neginf=0.0))
        return e.to(A), V.to(A)


def whiten(H, g, A, b, on):
    """Change of variables u = L'x with H = LL', and constraint rows scaled to unit length."""
    L = torch.linalg.cholesky(H)
    W = torch.linalg.solve_triangular(L, A.transpose(1, 2), upper=False)
    scale = W.norm(dim=1).clamp_min(1e-9)
    W = W / scale[:, None] * on[:, None]
    b = torch.where(on, b / scale, torch.full_like(b, -1e3))
    u0 = -torch.linalg.solve_triangular(L, g[..., None], upper=False)[..., 0]
    return L, W, b, u0


def unwhiten(L, u):
    return torch.linalg.solve_triangular(L.transpose(1, 2), u[..., None], upper=True)[..., 0]


def interior_point(H, g, A, b, on, rho=1e5, iters=40, tol=1e-10):
    """Predictor-corrector method for min 1/2 x'Hx + g'x + rho * sum(s), s.t. Ax + s >= b, s >= 0. -> x, multipliers"""
    L, W, b, u0 = whiten(H, g, A, b, on)
    n = b.shape[1]

    def Wm(x):
        return (W * x[:, None]).sum(2)

    def Wt(u):
        return (W * u[..., None]).sum(1)

    def max_step(v, dv):
        return torch.where(dv < 0, -v / dv.clamp(max=-1e-300), torch.full_like(v, 1e9)).amin(1)

    u = u0.clone()
    r = Wt(u) - b
    vm = (-r).amax(1, keepdim=True)
    free = vm[:, 0] <= 0
    vm = vm.clamp_min(1e-3)
    m0 = vm**2 / n**0.5
    y = torch.maximum(r, vm)
    l = m0 / y
    s = (m0 / rho).expand_as(b).clone()
    eye = torch.eye(H.shape[1], dtype=H.dtype, device=H.device)
    for _ in range(iters):
        rd = u - u0 - Wm(l)
        rp = Wt(u) + s - b - y
        q = rho - l
        mu = ((l * y).sum(1) + (q * s).sum(1)) / (2 * n)
        done = free | (mu < tol) & (rd.abs().amax(1) < 1e-8) & (rp.abs().amax(1) < 1e-8)
        if bool(done.all()):
            break
        D = y + l * s / q
        M = eye + (W * torch.where(done[:, None], torch.zeros_like(l), l / D)[:, None]) @ W.transpose(1, 2)
        C, bad = torch.linalg.cholesky_ex(M)
        done = done | (bad > 0)
        C = torch.where((bad > 0)[:, None, None], eye, C)

        def direction(c1, c2):
            h = (c1 - l * rp - l * c2 / q) / D
            du = torch.cholesky_solve((-rd + Wm(h))[..., None], C)[..., 0]
            dl = h - l * Wt(du) / D
            ds = (c2 + s * dl) / q
            return du, dl, ds, Wt(du) + ds + rp

        du, dl, ds, dy = direction(-l * y, -q * s)
        ap = torch.minimum(max_step(y, dy), max_step(s, ds)).clamp(max=1)
        ad = torch.minimum(max_step(l, dl), max_step(q, -dl)).clamp(max=1)
        gap = ((l + ad[:, None] * dl) * (y + ap[:, None] * dy)).sum(1)
        gap = (gap + ((q - ad[:, None] * dl) * (s + ap[:, None] * ds)).sum(1)) / (2 * n)
        sigma = ((gap / mu.clamp_min(1e-300)).clamp(0, 1) ** 3 * mu)[:, None]
        du, dl, ds, dy = direction(sigma - l * y - dl * dy, sigma - q * s + dl * ds)
        a = torch.minimum(torch.minimum(max_step(y, dy), max_step(s, ds)), torch.minimum(max_step(l, dl), max_step(q, -dl)))
        a = ((0.995 * a).clamp(max=1) * ~done)[:, None]
        u, l, s, y = u + a * du, l + a * dl, s + a * ds, y + a * dy
    return unwhiten(L, u), l * on * ~free[:, None]


def _active_set_single(W, b, u0, add, rounds, tol):
    """min 1/2 |u - u0|^2  s.t. W'u >= b -> u, indices and multipliers of the active constraints, failure flag"""
    u = u0
    keep, y = np.zeros(0, int), np.zeros(0)
    f = np.zeros(len(u0) + 1)
    f[-1] = 1
    for _ in range(rounds):
        e = b - u @ W
        i = np.argpartition(-e, add)[:add] if len(e) > add else np.arange(len(e))
        i = i[np.argsort(-e[i], kind="stable")]
        violated = e[i] > tol
        if not violated.any():
            return u, keep, y, False
        violated &= ~np.isin(i, keep)
        if not violated.any():  # only constraints that are already included are violated: numerical limit
            return u, keep, y, True
        keep = np.r_[keep, i[violated]]
        A = W[:, keep]
        h = b[keep] - u0 @ A
        scale = np.abs(h).max()
        E = np.vstack([A, h / scale])
        try:
            v, residual = nnls(E, f, maxiter=2000)
        except RuntimeError:
            residual = 0
        d = E @ v - f if residual > 1e-7 else None
        if d is None or -d[-1] < 1e-12:  # infeasible
            return u0, keep[:0], y[:0], True
        v = v / -d[-1] * scale
        pos = v > 0
        keep, y = keep[pos], v[pos]
        u = u0 + A[:, pos] @ y
    return u, keep, y, True


def solve_qp(H, g, A, b, on, add=6, rounds=40, tol=1e-9):
    """``on`` marks the constraints to use. -> x, multipliers, whitened rows W, Cholesky factor L, infeasible (b,)"""
    n = len(H)
    finite = torch.stack([torch.isfinite(v).flatten(1).all(1) for v in (H, g, A, b)]).all(0)
    bad = ~finite
    if bad.any():
        q = bad[:, None]
        H = torch.where(q[..., None], torch.eye(H.shape[1], dtype=H.dtype, device=H.device), H)
        g, A, b, on = g.masked_fill(q, 0.0), A.masked_fill(q[..., None], 0.0), b.masked_fill(q, -1.0), on & ~q
    L, W, bw, u0 = whiten(H, g, A, b, on)
    Wc, bc, uc = (v.cpu().numpy() for v in (W, bw, u0))
    result = [_active_set_single(Wc[i], bc[i], uc[i], add, rounds, tol) for i in range(n)]
    l = np.zeros(bc.shape)
    for i, (_, keep, y, _) in enumerate(result):
        l[i, keep] = y
    x = unwhiten(L, torch.from_numpy(np.stack([r[0] for r in result])).to(u0))
    l = torch.from_numpy(l).to(b)
    infeasible = torch.zeros(n, dtype=torch.bool, device=b.device)
    failed = [i for i, r in enumerate(result) if r[3]]
    if failed:
        e = torch.tensor(failed, device=b.device)
        x[e], l[e] = interior_point(H[e], g[e], A[e], b[e], on[e])
        infeasible[e] = ((b[e] - (A[e] @ x[e][..., None])[..., 0]) * on[e]).amax(1) > 1e-5
    # The interior-point method can diverge when no feasible point exists. Such samples count as infeasible.
    broken = bad | ~(x.abs().amax(1) < 1e6) | ~torch.isfinite(l).all(1)
    if broken.any():
        x = torch.where(broken[:, None], torch.full_like(x, 0.01), x)
        l = torch.where(broken[:, None], torch.zeros_like(l), l)
        infeasible = infeasible | broken
    return x, l, W, L, infeasible
