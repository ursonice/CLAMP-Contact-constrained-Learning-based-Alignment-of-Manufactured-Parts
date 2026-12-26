"""Constrained solver: the pose-bend problem with hard contact constraints, as a differentiable layer.

    z* = argmin_z 1/2 sum_i |y_i(z) - yhat_i|^2_{P_i} + 1/2 |z|^2   s.t.  s_k(z) + a_k >= eta   for all k

It is solved by sequential quadratic programming (SQP) with check points in both directions, part against fixture and
fixture against part. Gradients with respect to yhat and P come from implicit differentiation of the optimality
conditions,

    dz* = -K d(grad F),   K = N (N' H N)^-1 N',   N = null space of the active constraints,

so the output does not move in directions that are blocked by the fixture.
"""

import torch

from .config import CHECK_EPS
from .geometry import apply_warp, unwarp, warp_gradient
from .pose import rotation_jacobian, skew
from .qp import eigh, solve_qp


def left_jacobian(w):
    """exp(w + d) = exp(J d) exp(w)"""
    a = w.norm(dim=1).clamp_min(1e-9)[:, None, None]
    K = skew(w)
    return torch.eye(3, dtype=w.dtype, device=w.device) + (1 - a.cos()) / a**2 * K + (a - a.sin()) / a**3 * K @ K


class ConstrainedSolver:
    BAND = 0.15  # mm, constraints closer than margin + BAND enter the QP
    REACH = 0.1  # mm, movement after which the candidates are selected again
    TRUST = 0.25  # mm, largest keypoint movement per iteration
    MARGINS = (0.003, 0.006, 0.012)  # mm, safety margin eta, increased only when the dense check fails
    MEMORY = 8  # active constraints remembered from each of the last three iterations

    def __init__(self, pose, contact, iters=30, tol=1e-4, candidates=4096, extra=1024):
        self.pose, self.contact = pose, contact
        self.iters, self.tol, self.extra = iters, tol, extra
        K = contact
        self.n_part, self.n_fixture = len(K.part_points), len(K.fixture_points)
        self.n_candidates = min(candidates, self.n_part), min(candidates, self.n_fixture)
        # Candidate points first, followed by the points of the dense check (part points in the network frame).
        self.X = torch.cat([K.part_points, K.part_dense]) @ K.A.T
        self.XB = torch.cat([K.part_basis, K.part_dense_basis])
        self.Y = torch.cat([K.fixture_points, K.fixture_dense])
        self.new_part = self._not_in(K.part_dense, K.part_points)
        self.new_fixture = self._not_in(K.fixture_dense, K.fixture_points)

    @staticmethod
    def _not_in(P, Q):
        return torch.cat([torch.cdist(p, Q).amin(1) for p in P.split(4000)]) > 1e-6

    def _tolerances(self):
        K = self.contact
        return torch.cat([K.part_tol, K.part_dense_tol]), torch.cat([K.fixture_tol, K.fixture_dense_tol])

    def _decode(self, z):
        d = self.pose.mu + z @ self.pose.U.T
        return *self.pose.decode(z), left_jacobian(d[:, :3] / self.pose.radius) / self.pose.radius

    def _row(self, arm, g, gc, Jr):
        """Constraint gradient with respect to z from the gradient g at a point with lever arm ``arm``."""
        return torch.cat([torch.linalg.cross(arm, g) @ Jr, g, gc], -1) @ self.pose.U

    def constraints(self, z, w, i, j):
        """Values s_k + a_k (b, M) and gradients (b, M, dim) at part points i and fixture points j."""
        K, P, A = self.contact, self.pose, self.contact.A
        D = K.deformation
        axes = D.directions
        tol_part, tol_fixture = self._tolerances()
        R, t, c, Jr = self._decode(z)
        o = (R @ P.ctr + t)[:, None]

        B = self.XB[i]
        Y = P.place(self.X[i], B, R, t, c)
        s1, g = K.fixture_sd.precise(unwarp(Y @ A, w))
        g = warp_gradient(Y @ A, g, w) @ A.T
        gp = g @ R
        A1 = self._row(Y - o, g, torch.cat([gp[..., a : a + 1] * B for a in axes], -1), Jr)

        Rm, tm = K.to_mesh(R, t)
        y = apply_warp(self.Y[j], w)
        q = K.to_part(y, Rm, tm, c)
        s2, g = K.part_sd.precise(q, 2.0)
        g, B = D.pullback(q, c, g)
        gp = g @ A.T
        A2 = -self._row(y @ A.T - o, gp @ R.transpose(1, 2), torch.cat([gp[..., a : a + 1] * B for a in axes], -1), Jr)
        return torch.cat([s1 + tol_part[i], s2 + tol_fixture[j]], 1), torch.cat([A1, A2], 1)

    def objective(self, z, x, B, target, P):
        """-> gradient of F (differentiable in target and P), Gauss-Newton Hessian, keypoint Jacobian"""
        R, t, c, Jr = self._decode(z)
        y = self.pose.place(x, B, R, t, c)
        J = rotation_jacobian(y - (R @ self.pose.ctr + t)[:, None]) @ Jr[:, None]
        eye = torch.eye(3, dtype=z.dtype, device=z.device).expand(*y.shape[:2], 3, 3)
        G = torch.cat([J, eye, self.pose.coefficient_columns(R, B[None])], -1) @ self.pose.U
        PG = P @ G
        H = torch.einsum("bnij,bnik->bjk", G, PG) + torch.eye(self.pose.dim, dtype=z.dtype, device=z.device)
        return torch.einsum("bnij,bni->bj", PG, y - target) + z, H, G

    @torch.no_grad()
    def deepest(self, z, w):
        """Indices of the dense check points with the largest excess depth, without those that are already candidates."""
        out = []
        for part, fixture in self.contact.dense_distances(*self.pose.decode(z), w, far=2.0):
            i = torch.where(self.new_part, part, 9.0).topk(self.extra, largest=False).indices
            j = torch.where(self.new_fixture, fixture, 9.0).topk(self.extra, largest=False).indices
            out.append(torch.stack([self.n_part + i, self.n_fixture + j]))
        return out

    @torch.no_grad()
    def sqp(self, z, x, B, target, P, w, margin, extra=None):
        """extra: (2, b, E) dense check points that are always included. -> dict(z, converged, K, iterations, active)"""
        b, dim = z.shape
        dev = dict(dtype=z.dtype, device=z.device)
        z = z.clone()
        live = torch.arange(b, device=z.device)
        converged = torch.zeros(b, dtype=torch.bool, device=z.device)
        iterations, active, stuck = (torch.zeros(b, dtype=torch.long, device=z.device) for _ in range(3))
        K = torch.zeros(b, dim, dim, **dev)
        last, scale, moved = torch.zeros(b, **dev), torch.ones(b, **dev), torch.full((b,), 9.0, **dev)
        previous = torch.zeros_like(z)
        margin = torch.as_tensor(margin, **dev).expand(b)[:, None]
        chosen = []
        for side, m in enumerate(self.n_candidates):
            c = torch.zeros(b, m, dtype=torch.long, device=z.device)
            chosen.append(c if extra is None else torch.cat([c, extra[side]], 1))

        # Constraints that were active in the last three iterations. In a concave corner a point is blocked by two
        # faces, but the signed distance reports only the closer one; the memory keeps the other.
        n_mem = 3 * self.MEMORY
        mem_A, mem_c = torch.zeros(b, n_mem, dim, **dev), torch.zeros(b, n_mem, **dev)
        mem_i = torch.full((b, n_mem), -1, dtype=torch.long, device=z.device)

        for k in range(self.iters):
            q = live[moved[live] > self.REACH]
            if len(q):
                values = self.contact.distances(*self.pose.decode(z[q]), w[q])
                for c, v, m in zip(chosen, values, self.n_candidates):
                    c[q, :m] = v.topk(m, 1, largest=False).indices
                moved[q] = 0

            e, ze = live, z[live]
            v, A = self.constraints(ze, w[e], chosen[0][e], chosen[1][e])
            u = torch.cat([chosen[0][e], chosen[1][e] + len(self.X)], 1)

            # Add the remembered planes, unless they duplicate the current face or contradict it (convex edge).
            hit = u[:, None] == mem_i[e][..., None]
            at = hit.int().argmax(2)
            vm = mem_c[e] + (mem_A[e] * ze[:, None]).sum(2)
            A0 = A.gather(1, at[..., None].expand(-1, -1, dim))
            use = hit.any(2) & (mem_i[e] >= 0) & (vm >= v.gather(1, at) - 1e-6)
            use &= (mem_A[e] - A0).norm(dim=2) > 3e-3 * A0.norm(dim=2)
            v = torch.cat([v, torch.where(use, vm, 9.0)], 1)
            A, u = torch.cat([A, mem_A[e]], 1), torch.cat([u, mem_i[e]], 1)

            on = v < margin[e] + self.BAND
            r = int(on.sum(1).max().clamp_min(1))
            o = v.topk(r, 1, largest=False).indices
            u, v, on = u.gather(1, o), v.gather(1, o), on.gather(1, o)
            A = A.gather(1, o[..., None].expand(-1, -1, dim))
            g, H, G = self.objective(ze, x, B, target[e], P[e])
            d, l, Q, L, infeasible = solve_qp(H, g, A, margin[e] - v, on)
            stuck[e] = torch.where(infeasible, stuck[e] + 1, 0)

            top, li = l.topk(min(self.MEMORY, l.shape[1]), 1)
            slot = slice(self.MEMORY * (k % 3), self.MEMORY * (k % 3) + li.shape[1])
            Ai = A.gather(1, li[..., None].expand(-1, -1, dim))
            mem_A[e, slot] = Ai
            mem_c[e, slot] = v.gather(1, li) - (Ai * ze[:, None]).sum(2)
            mem_i[e, slot] = torch.where(top > 0, u.gather(1, li), -1)

            # Shorten the step when consecutive steps cancel each other and lengthen it when they agree (Aitken).
            step = (G @ d[:, None, :, None])[..., 0].norm(dim=-1).amax(1)
            ratio = (d * previous[e]).sum(1) / previous[e].square().sum(1).clamp_min(1e-300)
            small = (step < 2e-2) & (last[e] < 4e-2) & (k >= 3)
            scale[e] = torch.where(small, (scale[e] / (1 - ratio).clamp_min(1e-3)).clamp(0.02, 1.0), 1.0)
            previous[e] = d
            a = scale[e] * self.TRUST / step.clamp_min(self.TRUST)
            z[e] = ze + a[:, None] * d
            moved[e] += a * step
            iterations[e] += 1
            last[e] = step

            done = step < self.tol
            if done.any() or k == self.iters - 1:
                force = (l > 1e-6 * l.amax(1, keepdim=True).clamp_min(1.0)) & on
                E, V = eigh((Q * force[:, None]) @ Q.transpose(1, 2))
                N = V * (E < 1e-7 * E.amax(1, keepdim=True).clamp_min(1.0))[:, None]
                Li = torch.linalg.solve_triangular(L, torch.eye(dim, **dev).expand_as(L), upper=False)
                T = N.transpose(1, 2) @ Li
                K[e] = T.transpose(1, 2) @ T
                active[e] = force.sum(1)
            converged[e[done]] = True
            live = e[~done & (stuck[e] < 3)]  # give up after three infeasible QPs in a row
            if not len(live):
                break
        return dict(z=z, converged=converged, K=K, iterations=iterations, active=active)

    @torch.no_grad()
    def solve(self, z0, x, B, target, P, w):
        """Solve from the unconstrained solution z0, check the result densely and repeat up to six times if needed.

        Samples that did not converge or are deeper than 0.05 mm restart once from the mean training shape. The others
        continue with the deepest check points added to the constraints and, from the fourth attempt, a larger margin.
        -> dict(z, ok: dense check passed, converged, excess, K, iterations, active, tries)"""
        try:
            out = self._solve(z0, x, B, target, P, w)
        except torch.linalg.LinAlgError:  # a broken batch counts as failed instead of stopping the training
            b, dim = z0.shape
            no, zero = torch.zeros(b, dtype=torch.bool, device=z0.device), torch.zeros(b, dtype=torch.long, device=z0.device)
            K = torch.zeros(b, dim, dim, dtype=z0.dtype, device=z0.device)
            excess = torch.full_like(z0[:, 0], 9.0)
            counts = dict(iterations=zero, active=zero, tries=zero + 1)
            return dict(z=z0.clone(), ok=no, converged=no.clone(), excess=excess, K=K, **counts)
        finite = torch.isfinite(out["z"]).all(1)
        out["z"] = torch.where(finite[:, None], out["z"], 0.0)
        out["K"] = torch.where(finite[:, None, None], out["K"], 0.0)
        out["ok"], out["converged"] = out["ok"] & finite, out["converged"] & finite
        return out

    def _solve(self, z0, x, B, target, P, w):
        b, device = len(z0), z0.device

        def run(start, q, margin, extra=None):
            r = self.sqp(start, x, B, target[q], P[q], w[q], margin, extra)
            r["excess"] = self.contact.excess(*self.pose.decode(r["z"]), w[q])
            r["ok"] = r["excess"] <= CHECK_EPS
            return r

        best = run(z0, torch.arange(b, device=device), self.MARGINS[0])
        best["tries"] = torch.ones(b, dtype=torch.long, device=device)
        restarted = torch.zeros(b, dtype=torch.bool, device=device)
        current = {k: best[k].clone() for k in ("z", "converged", "excess")}
        extra = [None] * b
        for k in range(6):
            far = ~current["converged"] | (current["excess"] > 0.05)
            again = ~(best["ok"] & best["converged"]) & ((current["excess"] > CHECK_EPS) | (far & ~restarted))
            q = again.nonzero()[:, 0]
            if not len(q):
                break
            restart = far[q] & ~restarted[q]
            start = torch.where(restart[:, None], 0.0, current["z"][q])
            restarted[q] |= restart
            for a, (i, new) in enumerate(zip(q.tolist(), self.deepest(current["z"][q], w[q]))):
                extra[i] = new if extra[i] is None or restart[a] else torch.cat([extra[i], new], 1)
            width = max(extra[i].shape[1] for i in q.tolist())
            padded = [torch.cat([extra[i], extra[i][:, :1].expand(-1, width - extra[i].shape[1])], 1) for i in q.tolist()]
            r = run(start, q, self.MARGINS[min(max(k - 2, 0), 2)], torch.stack(padded, 1))
            for key in current:
                current[key][q] = r[key]
            good = r["ok"] & r["converged"]
            better = good | (~best["ok"][q] & (r["ok"] | (r["excess"] < best["excess"][q])))
            for key, v in r.items():
                best[key][q[better]] = v[better]
            best["tries"][q] += 1
        return best

    def __call__(self, z0, x, B, target, P, w):
        """Differentiable solve. ``use`` marks the samples that passed and converged; the others get no gradient."""
        out = self.solve(z0.detach(), x, B, target.detach(), P.detach(), w)
        out["use"] = out["ok"] & out["converged"]
        g = self.objective(out["z"], x, B, target, P)[0]
        dz = (out["K"] * out["use"][:, None, None] @ (g - g.detach())[..., None])[..., 0]
        out["z"] = out["z"] - dz
        return out
