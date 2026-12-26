"""Contact between the deformed part and the fixture: check points, tolerances and signed distances.

Contact is checked in both directions, at points of the part against the fixture and at points of the fixture
against the part. The tolerance at a check point is ``max(floor, overlap of the undeformed CAD model there)``.
Signed distances are in the mesh frame; R, t, c and w are given as in the network frame.
"""

import numpy as np
import torch

from .config import AXES
from .deformation import Deformation
from .geometry import SignedDistance, apply_warp, sample_surface, unwarp, warp_gradient, weld


def _first_in_cell(P, size):
    return np.unique(np.floor(P / size).astype(int), axis=0, return_index=True)[1]


def _cell_id(P, size):
    return np.unique(np.floor(P / size).astype(int), axis=0, return_inverse=True)[1].ravel()


class Contact:
    PART_DENSITY, FIXTURE_DENSITY = 60.0, 25.0  # dense check points per mm^2
    CELL = 1.2  # mm, at most one point per cell enters the soft penalty

    def __init__(self, part, floor, device="cuda:0"):
        self.device = device
        self.deformation = Deformation(part.grid, part.cfg.directions)
        self.A = self._t(AXES)
        self.part_vertices, self.part_faces = weld(part.part_vertices, part.part_faces)
        self.fixture_vertices, self.fixture_faces = weld(part.fixture_vertices, part.fixture_faces)
        self.part_sd = SignedDistance(self.part_vertices, self.part_faces, device)
        self.fixture_sd = SignedDistance(self.fixture_vertices, self.fixture_faces, device)
        self._build_part_points()
        self._build_fixture_points()
        self.set_floor(floor)

    def _t(self, a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float64, device=self.device)

    def _build_part_points(self):
        V, T = self.part_vertices, self.part_faces
        dense = self._t(np.vstack([V, sample_surface(V, T, self.PART_DENSITY, 1)]))
        s = self.fixture_sd(dense)[0]
        self.part_dense, self.part_dense_basis = dense, self.deformation.grid.basis(dense)
        self.part_dense_overlap = (-s).clamp_min(0.0)

        near = s < 1.6
        q, sq = dense[near].cpu().numpy(), s[near].cpu().numpy()
        i = np.unique(np.r_[_first_in_cell(q, 0.3), np.flatnonzero(sq < 0.02)[::5]])
        self.part_points = self._t(q[i])
        self.part_basis = self.deformation.grid.basis(self.part_points)
        self.part_overlap = (-self.fixture_sd(self.part_points)[0]).clamp_min(0.0)
        self.part_cell = torch.as_tensor(_cell_id(q[i], self.CELL), device=self.device)

    def _build_fixture_points(self):
        V, T = self.fixture_vertices, self.fixture_faces
        P = self._t(np.vstack([V, sample_surface(V, T, self.FIXTURE_DENSITY, 9)]))
        lo, hi = self._t(self.part_vertices.min(0) - 3), self._t(self.part_vertices.max(0) + 3)
        P = P[((P > lo) & (P < hi)).all(1)]
        s = self.part_sd(P)[0]
        P, s = P[s < 2.5], s[s < 2.5]

        # The overlapping spot moves with the pose, so a fixture point takes the largest design overlap within 1 mm.
        overlap = (-s).clamp_min(0.0)
        deep = overlap > 0.02
        if deep.any():
            Pd, od = P[deep].float(), overlap[deep]
            overlap = torch.cat(
                [
                    torch.maximum(o, torch.where(torch.cdist(p.float(), Pd) < 1.0, od[None], 0.0).amax(1))
                    for p, o in zip(P.split(8000), overlap.split(8000))
                ]
            )
        self.fixture_dense, self.fixture_dense_overlap = P, overlap

        q, sq = P.cpu().numpy(), s.cpu().numpy()
        i = np.unique(np.r_[_first_in_cell(q, 0.4), np.flatnonzero(sq < 0.05)[::3]])
        i = i[sq[i] < 1.6]
        self.fixture_points, self.fixture_overlap = P[i], overlap[i]
        self.fixture_cell = torch.as_tensor(_cell_id(q[i], self.CELL), device=self.device)

    def set_floor(self, floor):
        self.floor = floor
        self.part_tol = self.part_overlap.clamp_min(floor)
        self.part_dense_tol = self.part_dense_overlap.clamp_min(floor)
        self.fixture_tol = self.fixture_overlap.clamp_min(floor)
        self.fixture_dense_tol = self.fixture_dense_overlap.clamp_min(floor)

    def to_mesh(self, R, t):
        """Rigid pose of the network frame -> the same pose in the mesh frame."""
        return self.A.T @ R @ self.A, t @ self.A

    def place(self, P, B, R, t, c):
        """Mesh-frame part points (..., 3) -> placed points (b, N, 3), for a mesh-frame pose."""
        return self.deformation.apply(P, B, c) @ R.transpose(1, 2) + t[:, None]

    def to_part(self, Y, R, t, c):
        """Fixture-side points -> their positions on the undeformed part."""
        return self.deformation.undo((Y - t[:, None]) @ R, c)

    def fixture_distance(self, Y, w, grad=False):
        """Signed distance of placed points to the (deflected) fixture."""
        s, g = self.fixture_sd(unwarp(Y, w), vote=False)
        return (s, warp_gradient(Y, g, w)) if grad else s

    def distances(self, R, t, c, w):
        """Signed distance + tolerance at the candidate points: (b, N_part), (b, N_fixture)."""
        Rm, tm = self.to_mesh(R, t)
        s = self.fixture_distance(self.place(self.part_points, self.part_basis, Rm, tm, c), w)
        Y = apply_warp(self.fixture_points.expand(len(R), -1, -1), w)
        return s + self.part_tol, self.part_sd(self.to_part(Y, Rm, tm, c), 2.0)[0] + self.fixture_tol

    def dense_distances(self, R, t, c, w, far=1.0):
        """As :meth:`distances`, at the dense check points. Yields one sample at a time."""
        Rm, tm = self.to_mesh(R, t)
        for i in range(len(R)):
            a = Rm[i : i + 1], tm[i : i + 1], c[i : i + 1]
            wi = w[i : i + 1]
            s = self.fixture_distance(self.place(self.part_dense, self.part_dense_basis, *a), wi)
            Y = apply_warp(self.fixture_dense[None], wi)
            yield s[0] + self.part_dense_tol, self.part_sd(self.to_part(Y, *a), far)[0][0] + self.fixture_dense_tol

    @torch.no_grad()
    def excess(self, R, t, c, w):
        """Largest penetration depth beyond the tolerance over the dense check points (b,), in mm; negative = clearance."""
        return torch.stack([-torch.minimum(p.min(), f.min()) for p, f in self.dense_distances(R, t, c, w)])
