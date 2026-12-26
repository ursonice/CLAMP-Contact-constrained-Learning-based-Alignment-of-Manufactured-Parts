"""Training losses. All of them refer to the labels R, t, c, given as point positions on the CAD surface."""

import torch
import torch.nn.functional as F

from .network import knn

N_SURFACE = 2000  # random CAD points per step in the surface loss
VISIBLE = 0.8  # mm, a keypoint is visible if a scan point lies within this distance of its true position


def surface_error(net, z, label, index, height_weight=1.0):
    """RMS distance (b,) in mm between the CAD points placed with state z and with the label."""
    x, B = net.C[index], net.BC[index]
    e = net.pose.place(x, B, *net.pose.decode(z)) - net.pose.place(x, B, *label)
    w = torch.tensor([1.0, 1.0, height_weight], dtype=e.dtype, device=e.device)
    return (e.square() * w).sum(-1).mean(1).add(1e-10).sqrt()


def keypoint_loss(net, out, scan, label):
    """Negative log-likelihood of the true keypoint positions and visibility cross-entropy, summed over both stages.

    The squared Mahalanobis distance m is replaced by 6 sqrt(m) - 9 above m = 9, so that far-off keypoints keep a gradient
    without dominating the loss."""
    Y = net.pose.place(net.x, net.B, *label)
    b, n = Y.shape[:2]
    L = [len(p) for p in scan]
    visible = knn(Y.flatten(0, 1).float(), torch.cat(scan), 1, [n] * b, L, VISIBLE)[:, 0] >= 0
    visible = visible.view(b, n).float()
    loss = 0.0
    for o in out:
        e = (Y - o["y"]).float() - o["d"]
        m = torch.einsum("bni,bnij,bnj->bn", e, o["W"], e)
        rho = torch.where(m < 9, m, 6 * m.clamp(min=9).sqrt() - 9)
        nll = 0.5 * rho - 0.5 * torch.linalg.slogdet(o["W"].double())[1].float()
        loss = loss + (nll * visible).sum() / visible.sum() + F.binary_cross_entropy_with_logits(o["vis"], visible)
    return loss


class ClampLoss:
    """Loss of both training stages.

    pre-training (``solver`` is None): L_key + 3 (E_coarse + E_fine) + L_pen
    fine-tuning: L_key + 3 (E_coarse + E_constrained) + L_pen, where E_constrained is measured on the output of the
    constrained solver. Samples for which the solver failed do not contribute to E_constrained."""

    def __init__(self, net, penalty, height_weight, solver=None, surface_weight=3.0, penalty_weight=1.0):
        self.net, self.penalty, self.solver = net, penalty, solver
        self.height_weight, self.surface_weight, self.penalty_weight = height_weight, surface_weight, penalty_weight

    def __call__(self, out, batch):
        """batch: dict with scan (list), R, t, c, warp on the device of the network. -> loss, dict of statistics"""
        net = self.net
        label = batch["R"], batch["t"], batch["c"]
        coarse, fine = out
        loss = keypoint_loss(net, out, batch["scan"], label)
        penalty, excess = self.penalty(*net.pose.decode(fine["z"]), batch["warp"])
        info = dict(keypoint=loss.item(), penalty=penalty.mean().item(), penetrating=(excess > 0.005).double().mean().item())

        index = torch.randperm(len(net.C), device=net.C.device)[:N_SURFACE]
        coarse_error = surface_error(net, coarse["z"], label, index, self.height_weight).mean()
        if self.solver is None:
            final_error = surface_error(net, fine["z"], label, index, self.height_weight).mean()
        else:
            target = fine["y"] + fine["d"].double()
            r = self.solver(fine["z"], net.x, net.B, target, net.precision(fine), batch["warp"])
            used = r["use"].nonzero()[:, 0]
            final_error = surface_error(net, r["z"][used], [v[used] for v in label], index, self.height_weight)
            final_error = final_error.sum() / len(target)
            info.update(solver_failed=1 - r["use"].double().mean().item(), in_contact=(r["active"] > 0).double().mean().item())
        info.update(coarse=coarse_error.item(), final=final_error.item())
        loss = loss + (self.surface_weight * (coarse_error + final_error) + self.penalty_weight * penalty.mean()).float()
        return loss, info
