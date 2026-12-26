"""CLAMP network.

KPFCN with shared weights for CAD and scan (voxels 0.3 -> 0.6 -> 1.2 -> 2.4 mm)
-> global self- and cross-attention with 3D rotary position embedding on the 2.4 mm level
-> local attention from the CAD keypoints to nearby scan points (coarse: 4.5 mm, fine: 2 mm)
-> displacement d, directional precision W and visibility per keypoint
-> pose-bend solver (R, t, c).

Point clouds of a batch are concatenated and split with length lists. Parameter names are kept short because they are
the keys of the checkpoints.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import WARP_TERMS
from .pose import PRIOR_KEYS, PoseBend

VOXEL = (0.3, 0.6, 1.2, 2.4)  # mm


# ---------------------------------------------------------------- point cloud operations


def batch_index(L, device):
    return torch.repeat_interleave(torch.arange(len(L), device=device), torch.tensor(L, device=device))


@torch.no_grad()
def knn(q, s, k, q_len, s_len, r):
    """Up to k nearest points of s within radius r of every q, per batch element. Global indices, -1 where missing."""
    device = q.device
    lo = torch.minimum(q.amin(0), s.amin(0)) - 2 * r
    dims = ((torch.maximum(q.amax(0), s.amax(0)) - lo) / r).floor().long() + 3

    def key(cell, b):
        return ((b * dims[0] + cell[..., 0]) * dims[1] + cell[..., 1]) * dims[2] + cell[..., 2]

    keys, order = key(((s - lo) / r).floor().long(), batch_index(s_len, device)).sort()
    cells, count = keys.unique_consecutive(return_counts=True)
    start = count.cumsum(0) - count
    slots = torch.arange(int(count.max()), device=device)
    offsets = torch.stack(torch.meshgrid(*[torch.arange(-1, 2, device=device)] * 3, indexing="ij"), -1).view(-1, 3)
    s_sorted = s[order]

    out = []
    for Q, b in zip(q.split(32768), batch_index(q_len, device).split(32768)):
        kq = key(((Q - lo) / r).floor().long()[:, None] + offsets, b[:, None])
        a = torch.searchsorted(cells, kq).clamp(max=len(cells) - 1)
        cand = start[a][..., None] + slots
        valid = ((cells[a] == kq)[..., None] & (slots < count[a][..., None])).flatten(1)
        width = int(valid.sum(1).max().clamp(min=1))
        if width < valid.shape[1]:
            front = valid.to(torch.uint8).argsort(1, descending=True)[:, :width]
        else:
            front = torch.arange(valid.shape[1], device=device).expand(len(Q), -1)
        cand, valid = cand.flatten(1).gather(1, front), valid.gather(1, front)
        d = torch.where(valid, ((s_sorted[cand.clamp(max=len(s) - 1)] - Q[:, None]) ** 2).sum(-1), torch.inf)
        kk = min(k, d.shape[1])
        d, i = d.topk(kk, 1, largest=False)
        i = torch.where(d <= r * r, order[cand.gather(1, i).clamp(max=len(s) - 1)], -1)
        out.append(F.pad(i, (0, k - kk), value=-1))
    return torch.cat(out)


def voxel_average(P, X, L, size):
    """Average positions P and features X in voxels, per batch element."""
    b = batch_index(L, P.device)
    k = torch.cat([b[:, None], (P / size).floor().long() + 100000], 1)
    k = ((k[:, 0] * 200003 + k[:, 1]) * 200003 + k[:, 2]) * 200003 + k[:, 3]
    u, inverse = k.unique(return_inverse=True)
    n = torch.zeros(len(u), 1, device=P.device).index_add_(0, inverse, torch.ones(len(P), 1, device=P.device))

    def mean(V):
        return torch.zeros(len(u), V.shape[1], device=P.device).index_add_(0, inverse, V) / n

    owner = torch.zeros(len(u), dtype=torch.long, device=P.device).scatter_(0, inverse, b)
    order = owner.argsort(stable=True)
    return mean(P)[order], mean(X)[order], torch.bincount(owner, minlength=len(L)).tolist()


def take(x, i):
    """x[i], with a zero vector for i = -1"""
    padded = torch.cat([x, x.new_zeros(1, *x.shape[1:])])
    return padded.index_select(0, torch.where(i < 0, len(x), i).flatten()).view(*i.shape, *x.shape[1:])


def pyramid(P, X, L):
    """Point levels with their neighbour, pooling and upsampling indices."""
    P, X, L = voxel_average(P, X, L, VOXEL[0])
    levels = [dict(p=P, L=L, x=X)]
    for size in VOXEL[1:]:
        p = levels[-1]["p"]
        p, _, n = voxel_average(p, p[:, :1], levels[-1]["L"], size)
        levels.append(dict(p=p, L=n))
    for a, size in zip(levels, VOXEL):
        a["nb"] = knn(a["p"], a["p"], 24, a["L"], a["L"], 2.5 * size)
    for fine, coarse, sf, sc in zip(levels, levels[1:], VOXEL, VOXEL[1:]):
        coarse["down"] = knn(coarse["p"], fine["p"], 24, coarse["L"], fine["L"], 2.5 * sf * 1.2)
        fine["up"] = knn(fine["p"], coarse["p"], 1, fine["L"], coarse["L"], 1.8 * sc)[:, 0]
    return levels


# ---------------------------------------------------------------- shared-weight KPFCN backbone


def kernel_points(n=15):
    """One point at the centre and n - 1 spread inside the unit ball by repulsion."""
    p = np.random.default_rng(0).normal(size=(n, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True) * 1.5
    p[0] = 0
    for _ in range(800):
        d = p[:, None] - p[None]
        r2 = (d**2).sum(-1) + np.eye(n)
        f = (d / r2[..., None] ** 1.5).sum(1) * 0.02 - p * 0.06
        f[0] = 0
        p = p + np.clip(f, -0.05, 0.05)
    return torch.from_numpy(p / np.abs(np.linalg.norm(p, axis=1)).max() * 0.66).float()


class KPConv(nn.Module):
    def __init__(self, c_in, c_out, size):
        super().__init__()
        self.register_buffer("k", kernel_points() * 2.5 * size)
        self.sigma = size
        self.w = nn.Parameter(torch.empty(15, c_in, c_out))
        nn.init.kaiming_uniform_(self.w, a=math.sqrt(5))

    def forward(self, q, p, x, nb):
        v = take(p, nb) - q[:, None]
        d2 = (v**2).sum(-1, keepdim=True) - 2 * v @ self.k.T + (self.k**2).sum(-1)
        h = F.relu(1 - d2.clamp(min=0).sqrt() / self.sigma) * (nb >= 0)[..., None]
        y = torch.einsum("nkm,nkc->nmc", h, take(x, nb))
        return torch.einsum("nmc,mcd->nd", y, self.w) / (nb >= 0).sum(1, keepdim=True).clamp(min=1) ** 0.5


class ResidualBlock(nn.Module):
    def __init__(self, c_in, c_out, size):
        super().__init__()
        m = c_out // 4
        self.i = nn.Sequential(nn.Linear(c_in, m), nn.LayerNorm(m), nn.LeakyReLU(0.1))
        self.c = KPConv(m, m, size)
        self.o = nn.Sequential(nn.LayerNorm(m), nn.LeakyReLU(0.1), nn.Linear(m, c_out), nn.LayerNorm(c_out))
        self.s = nn.Linear(c_in, c_out) if c_in != c_out else nn.Identity()

    def forward(self, q, p, x, nb):
        skip = x if len(q) == len(p) else take(x, nb).masked_fill((nb < 0)[..., None], -1e4).amax(1)
        return F.leaky_relu(self.o(self.c(q, p, self.i(x), nb)) + self.s(skip), 0.1)


class KPFCN(nn.Module):
    def __init__(self, d, width=(64, 128, 256, 512)):
        super().__init__()
        self.i = nn.Linear(5, width[0])  # input: 1, normal, distance to the fixture
        self.a = nn.ModuleList([ResidualBlock(width[l], width[l], VOXEL[l]) for l in range(4)])
        self.d = nn.ModuleList([ResidualBlock(width[l], width[l + 1], VOXEL[l]) for l in range(3)])
        self.top = nn.Linear(width[3], d)
        up = [nn.Sequential(nn.Linear(d + width[l], d), nn.LayerNorm(d), nn.LeakyReLU(0.1)) for l in (2, 1)]
        self.u = nn.ModuleList(up)

    def forward(self, levels):
        """-> features on the 2.4, 1.2 and 0.6 mm levels"""
        x = self.i(levels[0]["x"])
        f = []
        for l, a in enumerate(levels):
            x = self.a[l](a["p"], a["p"], x, a["nb"])
            f.append(x)
            if l < 3:
                x = self.d[l](levels[l + 1]["p"], a["p"], x, levels[l + 1]["down"])
        t = self.top(f[3])
        a = self.u[0](torch.cat([t[levels[2]["up"]], f[2]], 1))
        return t, a, self.u[1](torch.cat([a[levels[1]["up"]], f[1]], 1))


# ---------------------------------------------------------------- attention


def rope(p, d):
    f = torch.exp(torch.arange(d // 6, device=p.device) * (-math.log(200.0) / (d // 6))) / VOXEL[3]
    a = (p[..., None] * f).flatten(-2)
    return a.cos(), a.sin()


def rotate(x, cs):
    c, s = cs
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)


class GlobalAttention(nn.Module):
    """Pre-normalised attention with learnable residual scales, which keeps the keypoint features distinct."""

    def __init__(self, d, heads=4):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.n1, self.n2, self.ny = (nn.LayerNorm(d) for _ in range(3))
        self.f = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.g1, self.g2 = nn.Parameter(torch.full((d,), 1e-2)), nn.Parameter(torch.full((d,), 1e-2))

    def forward(self, x, y, px, py, mask):
        def heads(z):
            return z.unflatten(-1, (self.h, -1)).transpose(1, 2)

        u, v = self.n1(x), self.ny(y)
        q, k = heads(rotate(self.q(u), px)), heads(rotate(self.k(v), py))
        a = F.scaled_dot_product_attention(q, k, heads(self.v(v)), attn_mask=mask[:, None, None])
        x = x + self.g1 * self.o(a.transpose(1, 2).flatten(2))
        return x + self.g2 * self.f(self.n2(x))


class LocalAttention(nn.Module):
    """Each CAD keypoint attends to the scan points within ``radius`` and predicts d, W and a visibility logit.

    The displacement starts from the attention-weighted distance along the CAD normal to the tangent planes of the
    neighbours, so an untrained layer behaves like one step of point-to-plane registration. The network learns the
    weights and a correction. W = L L^T + alpha n n^T is positive definite."""

    def __init__(self, d, radius, k, sigma, heads=4):
        super().__init__()
        self.r, self.kn, self.h = radius, k, heads
        self.q, self.kv = nn.Linear(d + 3, d), nn.Linear(d, 2 * d)
        self.g = nn.Sequential(nn.Linear(9, 64), nn.GELU(), nn.Linear(64, heads + d))
        self.m = nn.Sequential(nn.Linear(2 * d + 7 * heads + 6, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.out = nn.Linear(d, 12 + 2 * heads)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.out.bias.data[11 : 11 + heads] = torch.tensor([0.0, 2.0, 4.0, 2.0])  # start mostly from the third head
        self.register_buffer("sig", torch.tensor(sigma))

    def forward(self, y, n, f, L, sp, sn, sf, sL, unmet):
        """y, n, f: keypoint positions, normals and features. sp, sn, sf: scan points, normals and features.
        unmet: part of the target of the previous stage that the solver could not follow."""
        h = self.h
        nb = knn(y, sp, self.kn, L, sL, self.r)
        ok = nb >= 0
        v, m = take(sp, nb) - y[:, None], take(sn, nb)
        nm = (m * n[:, None]).sum(-1)
        rho = ((v * m).sum(-1) / nm.clamp(min=0.3)).clamp(-self.r, self.r)
        facing = ok & (nm > 0.3)

        e = self.g(torch.cat([v / self.r, m, torch.stack([(v * n[:, None]).sum(-1), nm, rho], -1)], -1))
        q = self.q(torch.cat([f, n], 1)).unflatten(-1, (h, -1))
        K, V = self.kv(take(sf, nb)).chunk(2, -1)
        score = torch.einsum("nhc,nkhc->nkh", q, K.unflatten(-1, (h, -1))) / q.shape[-1] ** 0.5
        score = score + e[..., :h] - 0.5 * (v**2).sum(-1, keepdim=True) / self.sig**2

        def weights(valid):
            return score.masked_fill(~valid[..., None], -1e4).softmax(1) * valid.any(1)[:, None, None]

        a, af = weights(ok), weights(facing)
        o = torch.einsum("nkh,nkhc->nhc", a, (V + e[..., h:]).unflatten(-1, (h, -1))).flatten(1)
        dv, dm = torch.einsum("nkh,nkc->nhc", a, v), torch.einsum("nkh,nkc->nhc", a, m)
        rh = (af * rho[..., None]).sum(1)
        u = self.out(self.m(torch.cat([f, o, dv.flatten(1), dm.flatten(1), rh, n, unmet], 1)))

        d = u[:, :3] + n * (u[:, 11 : 11 + h].softmax(1) * rh).sum(1, keepdim=True)
        d = d + (u[:, 11 + h : 11 + 2 * h].tanh()[..., None] * dv).mean(1) + u[:, -1:].tanh() * unmet
        C = torch.zeros(len(y), 3, 3, device=y.device)
        C[:, range(3), range(3)] = (u[:, 3:6] - 1).clamp(-4, 3.5).exp()
        C[:, [1, 2, 2], [0, 0, 1]] = u[:, 6:9]
        W = C @ C.transpose(-1, -2) + (u[:, 10] + 3).clamp(-4, 7).exp()[:, None, None] * n[:, :, None] * n[:, None]
        return d, W, u[:, 9] + torch.where(facing.any(1), 1.0, -3.0)


# ---------------------------------------------------------------- full network


class ClampNet(nn.Module):
    def __init__(self, part, prior, d=264, layers=3):
        super().__init__()
        self.pose = PoseBend(part, prior)
        C = torch.from_numpy(part.cad_points)
        sdf = part.fixture_sdf()
        self.register_buffer("C", C)
        self.register_buffer("N", torch.from_numpy(part.cad_normals).float())
        self.register_buffer("BC", self.pose.basis(C))
        self.register_buffer("js", torch.from_numpy(sdf["s"].astype(np.float32))[None, None])
        self.register_buffer("jlo", torch.from_numpy(sdf["lo"]).float())
        self.sdf_step = float(sdf["h"])

        self.d = d
        self.enc = KPFCN(d)
        self.att = nn.ModuleList([GlobalAttention(d) for _ in range(2 * layers)])  # self, cross, self, cross, ...
        coarse, fine = (2.2, 1.2, 0.7, 0.4), (1.2, 0.7, 0.4, 0.2)
        self.loc = nn.ModuleList([LocalAttention(d, 4.5, 48, coarse), LocalAttention(d, 2.0, 40, fine)])
        # Neighbouring keypoints have similar errors, so the precisions are scaled by a learned factor per stage.
        self.logw = nn.Parameter(torch.tensor([-4.0, -4.0]))

        # The CAD model starts from the mean training shape (z = 0). Its point levels are the same for every scan.
        with torch.no_grad():
            z0 = torch.zeros(1, self.pose.dim, dtype=torch.float64)
            Y = self.pose.place(C, self.BC, *self.pose.decode(z0))[0].float()
            self.cad = pyramid(Y, torch.cat([self.normals(z0)[0], self.fixture_feature(Y)], 1), [len(Y)])
            nearest = torch.cdist(self.cad[3]["p"].double(), Y.double()).argmin(1)
        self.register_buffer("node", nearest)  # keypoints: CAD points closest to the 2.4 mm level
        self.register_buffer("x", C[nearest])
        self.register_buffer("B", self.BC[nearest])

    @classmethod
    def from_checkpoint(cls, part, path, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=False)["ema"]
        net = cls(part, {k: state[f"pose.{k}"] for k in PRIOR_KEYS})
        net.load_state_dict(state)
        return net.to(device).eval()

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        self.cad = [{k: fn(v) if torch.is_tensor(v) else v for k, v in level.items()} for level in self.cad]
        return self

    def normals(self, z, i=slice(None)):
        """CAD normals at state z. The tilt caused by the deformation (about 1 degree at most) is ignored."""
        return self.N[i] @ self.pose.decode(z)[0].float().transpose(-1, -2)

    def fixture_feature(self, P, warp=None, b=None):
        """Signed distance to the fixture, interpolated on a coarse grid. Input feature only, not used for contact."""
        if warp is not None:
            X, Z = P[:, 0].double() / 100, -P[:, 1].double() / 100
            w = warp[b]
            f = sum(w[:, k] * X**i * Z**j for k, (i, j) in enumerate(WARP_TERMS))
            P = torch.cat([P[:, :2], (P[:, 2].double() - f).float()[:, None]], 1)
        n = torch.tensor(self.js.shape[2:], device=P.device)
        g = ((P - self.jlo) / self.sdf_step / (n - 1) * 2 - 1).flip(-1)
        s = F.grid_sample(self.js, g[None, :, None, None], align_corners=True, padding_mode="border")
        return s.reshape(-1, 1).clamp(-2, 6) / 3

    def precision(self, out, stage=1):
        """P_i = exp(l) sigmoid(v_i) W_i"""
        return out["W"].double() * (out["vis"].detach().sigmoid() * self.logw[stage].exp()).double()[..., None, None]

    def forward(self, scan, scan_n, warp):
        """scan, scan_n: lists of (n, 3) points and normals. warp: fixture deflection (b, 10).

        -> [coarse, fine], each a dict with the state z, the keypoint positions y before the stage, d, W and vis."""
        b, device = len(scan), scan[0].device
        L = [len(p) for p in scan]
        P, N = torch.cat(scan), torch.cat(scan_n)
        lev = pyramid(P, torch.cat([N, self.fixture_feature(P, warp, batch_index(L, device))], 1), L)
        normals = [lev[0]["x"][:, :3]]
        for l in range(1, 3):
            normals.append(F.normalize(take(normals[-1], lev[l]["down"][:, :8]).sum(1), dim=1))

        def features(levels):
            x = levels[0]["x"]
            return self.enc([dict(levels[0], x=torch.cat([torch.ones(len(x), 1, device=device), x], 1)), *levels[1:]])

        T = features(lev)
        f, p = features(self.cad)[0].expand(b, -1, -1), self.cad[3]["p"].expand(b, -1, -1)
        n = f.shape[1]

        # global attention between CAD keypoints f and scan tokens g (padded)
        size = torch.tensor(lev[3]["L"], device=device)
        ms = torch.arange(int(size.max()), device=device)[None] < size[:, None]
        mf = torch.ones(b, n, dtype=torch.bool, device=device)
        g, r = torch.zeros(*ms.shape, self.d, device=device), torch.zeros(*ms.shape, 3, device=device)
        g[ms], r[ms] = T[0].to(g), lev[3]["p"]
        pf, pg = rope(p, self.d), rope(r, self.d)
        for own, cross in zip(self.att[::2], self.att[1::2]):
            f, g = own(f, f, pf, pf, mf), own(g, g, pg, pg, ms)
            f, g = cross(f, g, pf, pg, ms), cross(g, f, pg, pf, mf)

        # coarse (1.2 mm features) and fine (0.6 mm features) local attention, each followed by the pose-bend solver
        z = torch.zeros(b, self.pose.dim, dtype=torch.float64, device=device)
        out = []
        for i, (stage, l) in enumerate(zip(self.loc, (2, 1))):
            y = self.pose.place(self.x, self.B, *self.pose.decode(z))
            unmet = (out[-1]["y"] + out[-1]["d"].double() - y).float().detach() if out else y.new_zeros(b, n, 3).float()
            key = y.flatten(0, 1).float(), self.normals(z, self.node).flatten(0, 1), f.flatten(0, 1), [n] * b
            d, W, v = stage(*key, lev[l]["p"], normals[l], T[3 - l], lev[l]["L"], unmet.flatten(0, 1))
            o = dict(y=y, d=d.unflatten(0, (b, n)), W=W.unflatten(0, (b, n)), vis=v.unflatten(0, (b, n)))
            o["z"] = self.pose.solve(self.x, self.B, y + o["d"].double(), self.precision(o, i), iters=3)
            out.append(o)
            z = o["z"].detach()
        return out
