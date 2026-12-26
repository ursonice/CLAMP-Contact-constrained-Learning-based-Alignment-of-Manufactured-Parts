"""Downstream registration: rigid pose and residual deformation from the distances between the scan and the CAD surface.

    R15A  frame front: deformation along the height axis
    R16A  temples: deformation along all three axes

Both are the same algorithm and differ only in the displacement directions of the part (``PartConfig.directions``). It
alternates between the search for the closest surface points and a quadratic program under the contact constraints. The step
is computed from point-to-plane distances and accepted on the basis of the distances to the surface itself. The deformation
is penalised relative to a reference shape: the shape predicted by the network, or the CAD model if there is no prediction.
"""

import numpy as np
import torch
from scipy.optimize import linprog, nnls
from scipy.spatial.transform import Rotation

from .config import AXES, CONTACT_FLOOR
from .deformation import Deformation
from .geometry import SignedDistance, unwarp, warp_gradient, weld
from .surface import Surface

# All lengths in mm.
TUKEY = 0.30  # scale of the robust loss
NEAR = ((0.75, 25), (0.50, 80))  # stages: search distance, maximum number of iterations
FAR = ((1.50, 20), *NEAR)  # for a start that can be far from the solution
MAX_ROTATION, MAX_TRANSLATION, MAX_COEFFICIENT = np.radians(0.1), 0.1, 0.1  # largest update per iteration
VIOLATION_MARGIN = 0.003  # violations up to this depth do not count when a step is judged
SMALL_STEP, SMALL_STEPS = 1e-4, 4  # converged after this many consecutive accepted steps below SMALL_STEP
STATIONARY = 1e-3  # converged if the model predicts a relative decrease below this
VERTEX_EPS, FACE_EPS = 0.005, 0.010  # accepted excess depth at the vertices and between them
CANDIDATES, LINEARISED = 2.5, 0.6  # distance to the fixture up to which points are tracked / enter the quadratic program
COARSE, FINE = 0.10, 0.02  # sample spacing of the check between the vertices
SEARCH_MARGIN = 0.06  # faces that come this close to the tolerance are sampled finely
CUT_ROUNDS, CUT_POINTS = 6, 400  # repetitions with added constraint points, points added per repetition

BENDING, RIDGE, RIGID = 1.0, 1e-6, 1e3  # weights of the regularisation


class DegenerateFace(ValueError):
    """A scan point lies next to a face without area, which has no normal."""


def tukey_loss(r):
    a = (r.abs() / TUKEY).clamp(max=1.0)
    return TUKEY**2 / 6 * (1 - (1 - a**2) ** 3)


def tukey_weight(r):
    return (1 - (r / TUKEY) ** 2).clamp_min(0.0) ** 2


# ---------------------------------------------------------------- quadratic and linear programs


class LeastDistance:
    """min 1/2 x'Hx - g'x  s.t.  A x >= b, solved as a non-negative least-squares problem (Lawson and Hanson)."""

    def __init__(self, H, g):
        self.x0 = np.linalg.solve(H, g)
        self.W = np.linalg.inv(np.linalg.cholesky(H)).T

    def solve(self, A, b):
        """-> x, or None if there is no feasible point"""
        E, f = A @ self.W, b - A @ self.x0
        scale = np.linalg.norm(E, axis=1)
        scale[scale == 0] = 1.0
        E, f = E / scale[:, None], f / scale
        if (f <= 0).all():
            return self.x0
        M = np.vstack([E.T, f])
        e = np.zeros(len(M))
        e[-1] = 1.0
        r = M @ nnls(M, e, maxiter=50 * M.shape[1])[0] - e
        if np.linalg.norm(r) < 1e-10 or abs(r[-1]) < 1e-12:
            return None
        return self.x0 - self.W @ (r[:-1] / r[-1])


def _with_active_rows(solve, slack, rows, n_rows, add=400, tol=1e-9, rounds=40):
    """Solve with a subset of the constraint rows and add violated rows until all hold."""
    for _ in range(rounds):
        x = solve(rows)
        if x is None:
            return None
        s = slack(x)
        violated = np.setdiff1d(np.flatnonzero(s < -tol), rows)
        if not len(violated):
            return x
        rows = np.union1d(rows, violated[np.argsort(s[violated])[:add]])
    return solve(np.arange(n_rows))


def constrained_step(problem, A, b, cap):
    """Minimiser of ``problem`` with A x >= b and |x| <= cap, or None"""
    box, limit = np.vstack([np.eye(len(cap)), -np.eye(len(cap))]), np.r_[-cap, -cap]
    s = A @ problem.x0 - b
    first = np.flatnonzero(s < 0)
    first = np.sort(first[np.argsort(s[first])[:400]])
    solve = lambda W: problem.solve(np.vstack([A[W], box]), np.r_[b[W], limit])
    return _with_active_rows(solve, lambda x: A @ x - b, first, len(A))


def least_violation(A, b, cap):
    """min v  s.t.  A x + v >= b, |x| <= cap, v >= 0. -> x, v"""
    bounds = [(-u, u) for u in cap] + [(0, None)]
    cost = np.r_[np.zeros(len(cap)), 1.0]

    def solve(W):
        r = linprog(cost, A_ub=-np.c_[A[W], np.ones(len(W))], b_ub=-b[W], bounds=bounds, method="highs")
        return r.x if r.status == 0 else None

    x = _with_active_rows(solve, lambda x: A @ x[:-1] + x[-1] - b, np.sort(np.argsort(-b)[:400]), len(A))
    return (np.zeros(len(cap)), b.max()) if x is None else (x[:-1], x[-1])


# ---------------------------------------------------------------- regularisation


def bending_operator(grid):
    """Second differences of the spline coefficients in both plane directions and the mixed difference, per mm^2"""
    d1, d2 = (lambda n: np.diff(np.eye(n), axis=0)), (lambda n: np.diff(np.eye(n), 2, axis=0))
    nx, nz = grid.nx, grid.nz
    rows = [np.kron(d2(nx), np.eye(nz)), np.kron(np.eye(nx), d2(nz)), 2**0.5 * np.kron(d1(nx), d1(nz))]
    return np.vstack(rows) / grid.h**2


def stiffness(deformation, V, B):
    """Regularisation matrix for one registration point, for the CAD vertices V (mesh frame) with spline basis B.

    It penalises curvature in every direction, and the components of the deformation that a rigid motion can produce as well:
    for the height direction the mean and the two tilts, for the plane two translations and one rotation."""
    L = bending_operator(deformation.grid)
    K, D = deformation.K, deformation.directions
    bend = BENDING * L.T @ L / len(L) + RIDGE / K * np.eye(K)
    x, y = V[:, 0] - V[:, 0].mean(), -(V[:, 2] - V[:, 2].mean())  # plane coordinates of the network frame
    mean = lambda f: (B.T @ torch.as_tensor(f, device=B.device)).cpu().numpy() / len(V)
    one, size = mean(np.ones(len(V))), max(abs(x).max(), abs(y).max())
    modes = [{2: one}, {2: mean(x / abs(x).max())}, {2: mean(y / abs(y).max())}]
    if 0 in D and 1 in D:
        modes += [{0: one}, {1: one}, {0: mean(-y / size), 1: mean(x / size)}]
    Q = np.array([np.concatenate([m.get(d, np.zeros(K)) for d in D]) for m in modes])
    return np.kron(np.eye(len(D)), bend) + RIGID * Q.T @ Q


# ---------------------------------------------------------------- registration


def _samples(corners, spacing, limit=2_000_000):
    """Regular grid of points on every triangle, corners included. Yields points (n, 3) and the triangle of each."""
    edge = (corners - corners.roll(1, 1)).norm(dim=2).amax(1)
    parts = (edge / spacing).ceil().clamp(1, 400).long()
    batch, size = [], 0
    for n in parts.unique().tolist():
        i, j = torch.meshgrid(*[torch.arange(n + 1, device=corners.device)] * 2, indexing="ij")
        keep = i + j <= n
        u, v = i[keep].double() / n, j[keep].double() / n
        w = torch.stack([1 - u - v, u, v], 1)
        for own in (parts == n).nonzero()[:, 0].split(max(1, limit // len(w))):
            batch.append((torch.einsum("mk,nkd->nmd", w, corners[own]).reshape(-1, 3), own.repeat_interleave(len(w))))
            size += len(batch[-1][0])
            if size > limit:
                yield tuple(map(torch.cat, zip(*batch)))
                batch, size = [], 0
    if batch:
        yield tuple(map(torch.cat, zip(*batch)))


class DownstreamRegistration:
    def __init__(self, part, device="cuda:0"):
        """part: PartData"""
        self.device = device
        self.deformation = Deformation(part.grid, part.cfg.directions)
        self.axes = self._t(AXES)
        self.directions = self.axes[list(part.cfg.directions)]  # displacement directions in the mesh frame
        self.V, self.F = self._t(part.part_vertices), torch.as_tensor(part.part_faces.astype(np.int64), device=device)
        self.fixture = SignedDistance(*weld(part.fixture_vertices, part.fixture_faces), device)
        self.surface = Surface(part.part_vertices, part.part_faces, device)
        self.K = stiffness(self.deformation, part.part_vertices, self.deformation.grid.basis(self.V))
        corners = self.V[self.F]
        self.longest_edge = (corners - corners.roll(1, 1)).norm(dim=2).amax(1)
        self.tolerance = self._tolerance(self.V)

    def _t(self, a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float64, device=self.device)

    def _tolerance(self, P):
        """Accepted penetration depth at the design positions P: the design overlap, but at least 0.1 mm"""
        return (-self.fixture(P, CANDIDATES)[0]).clamp_min(CONTACT_FLOOR)

    # The state of the fit is T = (R, t), which maps scan points to the part, and the residual coefficients c.

    def _shape(self, P, B, c):
        return P + B @ self.deformation.coefficients_mesh(c)

    def _undo(self, P, c):
        return self.deformation.undo(P[None], c[None])[0]

    def _place(self, P, T):
        """Points of the part -> fixture"""
        return (P - T[1]) @ T[0]

    def _fixture_distance(self, Y, far):
        return self.fixture(unwarp(Y[None], self.warp)[0], far)

    def _match(self, T, c, radius):
        """Closest surface points and objective. The objective is NaN next to a face without a normal."""
        self.surface.move(self._shape(self.reference, self.basis, c))
        X = self.points @ T[0].T + T[1]
        hit = self.surface(X)
        used = hit["dist"] < radius
        loss = torch.where(used, tukey_loss(hit["dist"]), TUKEY**2 / 6).sum() + 0.5 * c @ self.R @ c
        finite = torch.isfinite(hit["plane"][used]).all()
        return dict(hit, X=X, used=used, objective=loss.item() / len(X) if finite else float("nan"))

    def _contact(self, T, c):
        """Constraint points near the fixture: positions, basis, distance to the limit and its gradient"""
        P = self._shape(self.check_points, self.check_basis, c)
        Y = self._place(P, T)
        if self.near is None or (Y[::50] - self.near_from).abs().max() > 1.0:
            self.near = (self._fixture_distance(Y, 2 * CANDIDATES)[0].abs() < CANDIDATES).nonzero()[:, 0]
            self.near_from = Y[::50]
            self.near_basis = self.check_basis[self.near]
        Y = Y[self.near]
        s, g = self._fixture_distance(Y, 2 * CANDIDATES)
        gap = s + self.check_tolerance[self.near]
        violation = max(0.0, -gap.min().item() - VIOLATION_MARGIN) if len(gap) else 0.0
        g = warp_gradient(Y[None], g[None], self.warp)[0]
        return dict(P=P[self.near], basis=self.near_basis, gap=gap, grad=g, violation=violation)

    def _directional(self, n, B):
        """Derivative of n . w(x; c) with respect to c for rows n (N, 3) and basis B (N, K)"""
        return ((n @ self.directions.T)[:, :, None] * B[:, None]).flatten(1)

    def _linearise(self, T, c, match, contact):
        """Gauss-Newton model of the data term and linearised contact constraints A x >= b, x = (rotation, translation, c)"""
        used = match["used"]
        n, r, X = match["normal"][used], match["plane"][used], match["X"][used]
        on_reference = (match["weights"][used][:, :, None] * self.reference[self.F[match["face"][used]]]).sum(1)
        J = torch.cat([torch.linalg.cross(X, n), n, -self._directional(n, self.deformation.grid.basis(on_reference))], 1)
        Jw = J * tukey_weight(r)[:, None]
        H, g = Jw.T @ J, -(Jw.T @ r)
        H[6:, 6:] += self.R
        g[6:] -= self.R @ c
        H += 1e-9 * H.trace() / len(H) * torch.eye(len(H), dtype=H.dtype, device=H.device)

        close = contact["gap"] < LINEARISED
        m, P = contact["grad"][close] @ T[0].T, contact["P"][close]
        A = torch.cat([torch.linalg.cross(m, P), -m, self._directional(m, contact["basis"][close])], 1)
        H, g, A, b = (v.cpu().numpy() for v in (H, g, A, -contact["gap"][close]))
        return dict(H=H, g=g, A=A, b=b, problem=LeastDistance(H, g))

    def _step(self, model, cap):
        """-> update x, predicted change of the objective"""
        A, b, problem = model["A"], model["b"], model["problem"]
        x = None
        if len(b) and b.max() > 0:
            if self.violation_left == 0:
                x = constrained_step(problem, A, b - 1e-7, cap)
            if x is None:  # the linearised constraints cannot all be met: allow the smallest possible violation
                fallback, self.violation_left = least_violation(A, b, cap)
                x = constrained_step(problem, A, b - self.violation_left - 1e-7, cap)
                x = fallback if x is None else x
        else:
            x = constrained_step(problem, A, b - 1e-7, cap)
            x = np.zeros(len(cap)) if x is None else x
        return x, (0.5 * x @ model["H"] @ x - model["g"] @ x) / len(self.points)

    def _move(self, T, c, x):
        D = self._t(Rotation.from_rotvec(x[:3]).as_matrix())
        return (D @ T[0], D @ T[1] + self._t(x[3:6])), c + self._t(x[6:])

    def _solve(self, T, c, stages):
        """-> T, c, iterations, stop reason of the last stage"""
        full = np.r_[[MAX_ROTATION] * 3, [MAX_TRANSLATION] * 3, [MAX_COEFFICIENT] * len(c)]
        total, contact = 0, self._contact(T, c)
        for radius, iterations in stages:
            match, model = self._match(T, c, radius), None
            if np.isnan(match["objective"]):
                raise DegenerateFace
            scale, small, reason = 1.0, 0, "maximum number of iterations"
            for _ in range(iterations):
                total += 1
                model = model or self._linearise(T, c, match, contact)
                x, predicted = self._step(model, full * scale)
                merit = match["objective"] + contact["violation"]
                accepted = False
                for alpha in (1.0, 0.5, 0.25, 0.125):
                    Tn, cn = self._move(T, c, alpha * x)
                    trial_contact = self._contact(Tn, cn)
                    if trial_contact["violation"] >= merit:
                        continue
                    trial = self._match(Tn, cn, radius)
                    if trial["objective"] + trial_contact["violation"] < merit - 1e-10:
                        accepted = True
                        break
                if accepted:
                    moved = (trial["X"][::10] - match["X"][::10]).square().sum(1).mean().sqrt().item()
                    moved += abs(alpha * x[6:]).max()
                    T, c, match, contact, model = Tn, cn, trial, trial_contact, None
                    scale = min(1.0, 2 * scale)
                    small = small + 1 if moved < SMALL_STEP else 0
                    if small == SMALL_STEPS:
                        reason = "small steps"
                        break
                    continue
                small = 0
                if contact["violation"] <= VERTEX_EPS:
                    if scale < 1.0:
                        predicted = self._step(model, full)[1]
                    if -predicted < STATIONARY * match["objective"]:
                        reason = "stationary"
                        break
                scale /= 4
                if scale < 1 / 256:
                    reason = "stalled"
                    break
        return T, c, total, reason

    def _between_vertices(self, T, c):
        """Largest excess depth on the faces near the fixture, and the deepest points as new constraint points
        (position on the reference shape, tolerance)."""
        V = self._shape(self.reference, self.basis, c)
        s = self._fixture_distance(self._place(V, T), 2.0 + self.longest_edge.max().item())[0]
        # No point of a triangle is farther than 0.58 times its longest edge from a vertex, so other faces cannot penetrate.
        corners = V[self.F[s[self.F].amin(1) < 0.1 + 0.6 * self.longest_edge]]

        def deep(S):
            """Points whose depth can come close to the tolerance, which is at least CONTACT_FLOOR"""
            depth = -self._fixture_distance(self._place(S, T), 1.5)[0]
            i = (depth > CONTACT_FLOOR - SEARCH_MARGIN).nonzero()[:, 0]
            return i, S[i], depth[i], depth[i] - self._tolerance(self._undo(S[i], self.c_reference))

        points, excess = [], []
        hot = torch.full((len(corners),), -np.inf, dtype=torch.float64, device=self.device)
        for S, own in _samples(corners, COARSE):
            i, S, depth, e = deep(S)
            points.append(S[e > VERTEX_EPS])
            excess.append(e[e > VERTEX_EPS])
            near = e > -SEARCH_MARGIN
            hot.scatter_reduce_(0, own[i[near]], depth[near], "amax")
        hot = hot.argsort(descending=True)[: min(3000, int(torch.isfinite(hot).sum()))]
        for S, _ in _samples(corners[hot], FINE):
            _, S, _, e = deep(S)
            points.append(S[e > VERTEX_EPS])
            excess.append(e[e > VERTEX_EPS])
        excess = torch.cat(excess) if excess else hot.double()
        if not len(excess):
            return 0.0, None, None
        S = self._undo(torch.cat(points)[excess.argsort(descending=True)[:CUT_POINTS]], c)
        return excess.max().item(), S, self._tolerance(self._undo(S, self.c_reference))

    @torch.no_grad()
    def register(self, points, R=None, t=None, c=None, warp=None, stages=NEAR):
        """points (n, 3): registration points of one scan in the network frame.
        R, t: starting pose, by default the design pose. c: deformation of the reference shape, by default none.
        warp: deflection of the fixture (10,).

        -> dict: R, t, c_reference, c (residual deformation), vertices (registered CAD vertices, network frame), iterations,
        converged, feasible, success, stop, truncated_error, excess_vertices, excess_faces."""
        n = self.K.shape[0]
        self.points = self._t(points) @ self.axes
        self.warp = self._t(np.zeros(10) if warp is None else warp)[None]
        self.c_reference = self._t(np.zeros(n) if c is None else c)
        self.reference = self._shape(self.V, self.deformation.grid.basis(self.V), self.c_reference)
        self.basis = self.deformation.grid.basis(self.reference)
        self.R = self._t(self.K) * len(points)
        self.check_points, self.check_basis, self.check_tolerance = self.reference, self.basis, self.tolerance
        self.near, self.violation_left = None, 1.0

        # network frame, part -> fixture   to   mesh frame, fixture -> part
        Rm = self.axes.T @ self._t(np.eye(3) if R is None else R) @ self.axes
        U, _, W = torch.linalg.svd(Rm)
        Rm = U @ W
        T, c = (Rm.T, -Rm.T @ (self._t(np.zeros(3) if t is None else t) @ self.axes)), self._t(np.zeros(n))
        iterations, faces = 1, None
        try:
            T, c, iterations, stop = self._solve(T, c, stages)
            for _ in range(CUT_ROUNDS):
                faces, S, tolerance = self._between_vertices(T, c)
                if faces <= FACE_EPS:
                    break
                self.check_points = torch.cat([self.check_points, S])
                self.check_basis = torch.cat([self.check_basis, self.deformation.grid.basis(S)])
                self.check_tolerance = torch.cat([self.check_tolerance, tolerance])
                self.near, faces = None, None
                T, c, more, stop = self._solve(T, c, stages[-1:])
                iterations += more
        except DegenerateFace:
            stop = "face without area"

        V = self._place(self._shape(self.reference, self.basis, c), T)
        faces = self._between_vertices(T, c)[0] if faces is None else faces
        vertices = max(0.0, (-self._fixture_distance(V, 5.0)[0] - self.tolerance).max().item())
        match = self._match(T, c, NEAR[-1][0])
        error = torch.where(match["dist"] <= TUKEY, match["plane"] ** 2, TUKEY**2).mean().item()
        converged = stop in ("small steps", "stationary")
        feasible = vertices <= VERTEX_EPS and faces <= FACE_EPS
        Rn = self.axes @ T[0].T @ self.axes.T
        result = dict(R=Rn, t=self.axes @ (-T[0].T @ T[1]), c_reference=self.c_reference, c=c, vertices=V @ self.axes.T)
        result = {k: v.cpu().numpy() for k, v in result.items()}
        return result | dict(
            iterations=iterations, converged=converged, feasible=feasible, success=converged and feasible, stop=stop,
            truncated_error=error, excess_vertices=vertices, excess_faces=faces,
        )  # fmt: skip

    @torch.no_grad()
    def errors(self, points, result):
        """Errors of points (n, 3), network frame, against the registered surface: dict(plane, dist) of arrays (n,)"""
        self.surface.move(self._t(result["vertices"]) @ self.axes)
        hit = self.surface(self._t(points) @ self.axes)
        plane = torch.where(torch.isfinite(hit["plane"]), hit["plane"], hit["dist"])
        return dict(plane=plane.cpu().numpy(), dist=hit["dist"].cpu().numpy())
