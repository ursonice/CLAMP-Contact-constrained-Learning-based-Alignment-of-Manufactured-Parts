"""Conventional method: rigid registration from 19 poses, then the downstream registration from three starting poses.

It uses no network. The downstream registration is the same as for CLAMP (R15A or R16A), but the deformation is penalised
relative to the undeformed CAD model.
"""

import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .config import AXES, PARTS
from .downstream import FAR, NEAR, TUKEY, tukey_weight
from .surface import Surface

STAGES = ((3.0, 30), (1.5, 30), (0.75, 80), (0.5, 150))  # search distance (mm), maximum number of iterations
LEVELS = (1.0, 2.0, 3.0)  # rotation (degrees) and translation (mm) of the perturbed starts
STARTS_PER_LEVEL = 6
SMALL_STEP, SMALL_STEPS = 1e-3, 5  # converged after this many consecutive steps below SMALL_STEP (mm, RMS)
TIE_BAND = 1e-4  # mm, faces that count as equally close
PERTURBATION = 0.2  # degrees and mm, third start of the downstream registration


def _perturbation(directions, degrees, millimetres, centre):
    """Rotation about ``centre`` and translation along two random directions (6,)"""
    axis, shift = (v / np.linalg.norm(v) for v in (directions[:3], directions[3:]))
    R = Rotation.from_rotvec(axis * np.radians(degrees)).as_matrix()
    return R, centre - R @ centre + shift * millimetres


def _to_network(R, t):
    """Fixture -> part in the mesh frame   to   part -> fixture in the network frame"""
    return AXES @ R.T @ AXES.T, AXES @ (-R.T @ t)


class ConventionalMethod:
    def __init__(self, part, downstream):
        """part: PartData, downstream: DownstreamRegistration of the same part"""
        self.downstream, self.device = downstream, downstream.device
        self.surface = Surface(part.part_vertices, part.part_faces, self.device)
        # The directions are drawn once per part and are the same for every scan.
        index, n = list(PARTS).index(part.name), len(LEVELS) * STARTS_PER_LEVEL
        self.directions = np.random.default_rng(7).normal(size=((index + 1) * n, 6))[index * n :]
        self.perturbation = np.random.default_rng(20261030 + index).normal(size=6)

    def _starts(self, centre):
        yield np.eye(3), np.zeros(3)
        for k, d in enumerate(self.directions):
            level = LEVELS[k // STARTS_PER_LEVEL]
            yield _perturbation(d, level, level, centre)

    def _match(self, X, R, t):
        """X (n, 3), poses (s, ...) -> transformed points (s, n, 3) and the closest surface points"""
        Y = X @ R.transpose(1, 2) + t[:, None]
        hit = self.surface(Y.reshape(-1, 3), TIE_BAND)
        return Y, hit["normal"].view(Y.shape), hit["plane"].view(Y.shape[:2]), hit["dist"].view(Y.shape[:2])

    @torch.no_grad()
    def rigid(self, points):
        """Point-to-plane ICP with a Tukey loss from all starts at once. points: mesh frame.

        -> R, t (fixture -> part) of the converged start with the smallest truncated squared error"""
        X = torch.as_tensor(points, dtype=torch.float64, device=self.device)
        R, t = (torch.as_tensor(np.stack(v), device=self.device) for v in zip(*self._starts(points.mean(0))))
        n = len(R)
        stage, count, small = (np.zeros(n, int) for _ in range(3))
        converged = np.zeros(n, bool)
        while (active := np.flatnonzero(stage < len(STAGES))).size:
            a = torch.as_tensor(active, device=self.device)
            Y, N, r, dist = self._match(X, R[a], t[a])
            radius = torch.as_tensor([STAGES[s][0] for s in stage[active]], dtype=torch.float64, device=self.device)
            used = (dist < radius[:, None]) & torch.isfinite(r)
            w = torch.where(used, tukey_weight(r), 0.0)
            J = torch.where(used[..., None], torch.cat([torch.linalg.cross(Y, N), N], 2), 0.0)
            Jw = J * w[..., None]
            H = Jw.transpose(1, 2) @ J + 1e-12 * torch.eye(6, dtype=X.dtype, device=self.device)
            x = torch.linalg.solve(H, -(Jw * torch.where(used, r, 0.0)[..., None]).sum(1)).cpu().numpy()
            D = torch.as_tensor(Rotation.from_rotvec(x[:, :3]).as_matrix(), device=self.device)
            shift = torch.as_tensor(x[:, 3:], device=self.device)
            moved = (Y @ D.transpose(1, 2) + shift[:, None] - Y).square().sum(2).mean(1).sqrt().cpu().numpy()
            R[a], t[a] = D @ R[a], (D @ t[a][..., None])[..., 0] + shift

            count[active] += 1
            small[active] = np.where(moved < SMALL_STEP, small[active] + 1, 0)
            for i in active:
                if small[i] == SMALL_STEPS or count[i] == STAGES[stage[i]][1]:
                    converged[i] = small[i] == SMALL_STEPS  # the last stage counts
                    stage[i], count[i], small[i] = stage[i] + 1, 0, 0
        _, _, r, dist = self._match(X, R, t)
        error = torch.where(dist <= TUKEY, r**2, TUKEY**2).mean(1).cpu().numpy()
        best = min(range(n), key=lambda i: (not converged[i], error[i]))
        return R[best].cpu().numpy(), t[best].cpu().numpy()

    def register(self, points, warp=None):
        """points (n, 3): registration points in the network frame -> dict(best, starts, seconds).

        starts: result of every start by name; best: name of the selected one. seconds: rigid registration plus the longest
        start, i.e. the time needed when the three starts run in parallel."""
        begin = time.perf_counter()
        X = np.asarray(points, float) @ AXES
        R, t = self.rigid(X)
        D, shift = _perturbation(self.perturbation, PERTURBATION, PERTURBATION, (X @ R.T + t).mean(0))
        rigid_seconds = time.perf_counter() - begin
        poses = {
            "rigid": (*_to_network(R, t), NEAR),
            "design": (np.eye(3), np.zeros(3), FAR),
            "perturbed": (*_to_network(D @ R, D @ t + shift), NEAR),
        }
        starts, seconds = {}, []
        for name, (Rn, tn, stages) in poses.items():
            begin = time.perf_counter()
            starts[name] = self.downstream.register(points, Rn, tn, warp=warp, stages=stages)
            seconds.append(time.perf_counter() - begin)
        # converged and free of penetration first, then free of penetration, then the smallest error
        rank = lambda r: (not r["success"], not r["feasible"], r["truncated_error"])
        best = min(starts, key=lambda k: rank(starts[k]))
        return dict(best=best, starts=starts, seconds=rigid_seconds + max(seconds))
