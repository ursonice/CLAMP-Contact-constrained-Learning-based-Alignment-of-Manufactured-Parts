"""Inference: scan -> network -> constrained solver -> surface-wide certification."""

import numpy as np
import torch

from .certify import SurfaceCertifier
from .config import AXES, CONTACT_FLOOR, PartData
from .constrained import ConstrainedSolver
from .contact import Contact
from .data import network_input
from .network import ClampNet


class Clamp:
    def __init__(self, part, checkpoint, root="data", device="cuda:0"):
        data = PartData(part, root)
        self.device = device
        self.net = ClampNet.from_checkpoint(data, checkpoint, device)
        self.contact = Contact(data, CONTACT_FLOOR, device)
        self.solver = ConstrainedSolver(self.net.pose, self.contact)
        self.certifier = SurfaceCertifier(self.contact)

    def _certify(self, z, w):
        return self.certifier(*self.net.pose.decode(z), w)

    @torch.no_grad()
    def predict(self, scan, scan_n, warp):
        """scan, scan_n: lists of point and normal tensors. warp: fixture deflection (b, 10).

        A result that does not pass the certification is solved again with a larger safety margin.
        -> dict(z, z_unconstrained, certified (b,), certified_first (b,): before those repetitions)"""
        net, solver = self.net, self.solver
        fine = net(scan, scan_n, warp)[-1]
        target, P = fine["y"] + fine["d"].double(), net.precision(fine)
        z = solver.solve(fine["z"], net.x, net.B, target, P, warp)["z"]
        first = self._certify(z, warp)
        certified = first.clone()
        for margin in solver.MARGINS[1:]:
            q = (~certified).nonzero()[:, 0]
            if not len(q):
                break
            extra = torch.stack(solver.deepest(z[q], warp[q]), 1)
            z[q] = solver.sqp(z[q], net.x, net.B, target[q], P[q], warp[q], margin, extra)["z"]
            certified[q] = self._certify(z[q], warp[q])
        certified &= self.certifier.in_range(*net.pose.decode(z))
        return dict(z=z, z_unconstrained=fine["z"], certified=certified, certified_first=first)

    def register(self, points, fixture_warp=None, seed=0):
        """points (n, 3): part points of one scan in the network frame (fixture points removed), in mm.

        -> dict(R, t, c, certified). A CAD point x is placed at R [x + w(x; c)] + t."""
        P, n = network_input(np.asarray(points, float), np.random.default_rng(seed))
        w = np.zeros(10) if fixture_warp is None else np.asarray(fixture_warp, float)
        P, n, w = (torch.from_numpy(v).to(self.device) for v in (P, n, w))
        out = self.predict([P], [n], w[None])
        R, t, c = (v[0].cpu().numpy() for v in self.net.pose.decode(out["z"]))
        return dict(R=R, t=t, c=c, certified=bool(out["certified"][0]))


def mesh_frame_pose(R, t):
    """Pose of the network frame -> 4 x 4 matrix in the mesh frame, as a starting pose for a downstream registration.
    The deformation coefficients keep their meaning; c_z is the displacement along the height axis of both frames."""
    U, _, V = np.linalg.svd(R)
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = AXES.T @ U @ V @ AXES, AXES.T @ t
    return G
