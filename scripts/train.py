"""Train CLAMP for one part.

    python scripts/train.py front --stage pretrain --out runs/front_pretrain
    python scripts/train.py front --stage finetune --init runs/front_pretrain/best.pt --out runs/front

``pretrain`` uses the soft penetration penalty only. ``finetune`` starts from the averaged weights of the pre-training and
measures the surface loss after the constrained solver. Running the same command again resumes from ``last.pt``.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from clamp.config import CHECK_EPS, CONTACT_FLOOR, PARTS, PRETRAIN_FLOOR, PartData
from clamp.constrained import ConstrainedSolver
from clamp.contact import Contact
from clamp.data import ScanDataset, collate, init_worker, to_device
from clamp.losses import ClampLoss, surface_error
from clamp.network import ClampNet
from clamp.penalty import PenetrationPenalty
from clamp.pose import fit_prior

STAGES = {
    "pretrain": dict(epochs=20, lr=1e-3, floor=PRETRAIN_FLOOR, data_seed=0, order_seed=()),
    "finetune": dict(epochs=10, lr=3e-4, floor=CONTACT_FLOOR, data_seed=100, order_seed=(203,)),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="checkpoint of the pre-training (finetune only)")
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-samples", type=int, help="samples per epoch (default: all)")
    parser.add_argument("--val-samples", type=int, default=500)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if (args.stage == "finetune") != (args.init is not None):
        parser.error("--init is required for --stage finetune and not used otherwise")
    args.epochs = args.epochs or STAGES[args.stage]["epochs"]
    args.lr = args.lr or STAGES[args.stage]["lr"]
    return args


@torch.no_grad()
def validate(net, loader, contact, solver, device):
    """Mean and median surface error (mm) of the final output and share of penetrating samples."""
    error, excess, failed = [], [], []
    index = torch.arange(0, len(net.C), 3, device=device)
    for batch in loader:
        batch = to_device(batch, device)
        fine = net(batch["scan"], batch["scan_n"], batch["warp"])[-1]
        z = fine["z"]
        if solver is None:
            excess.append(contact.excess(*net.pose.decode(z), batch["warp"]))
        else:
            r = solver.solve(z, net.x, net.B, fine["y"] + fine["d"].double(), net.precision(fine), batch["warp"])
            z = r["z"]
            excess.append(r["excess"])
            failed.append(~(r["ok"] & r["converged"]))
        error.append(surface_error(net, z, (batch["R"], batch["t"], batch["c"]), index))
    error, excess = torch.cat(error), torch.cat(excess)
    out = dict(val_mean=error.mean().item(), val_median=error.median().item())
    out["val_penetrating"] = (excess > CHECK_EPS).double().mean().item()
    if failed:
        out["val_solver_failed"] = torch.cat(failed).double().mean().item()
    return out


def save(state, path):
    torch.save(state, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)


def main():
    args = parse_args()
    stage, device = STAGES[args.stage], args.device
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "args.json").write_text(json.dumps(vars(args), default=str, indent=1))
    torch.manual_seed(args.seed)

    train = ScanDataset(args.part, "train", args.data, seed=stage["data_seed"] + args.seed)
    val = ScanDataset(args.part, "val", args.data)
    loading = dict(num_workers=args.workers, collate_fn=collate, worker_init_fn=init_worker)
    val_index = range(0, len(val), max(1, len(val) // args.val_samples))
    val_loader = DataLoader(Subset(val, val_index), args.batch_size, **loading)

    part = PartData(args.part, args.data)
    prior = fit_prior(part, train.R, train.t, train.c)
    net, ema = ClampNet(part, prior).to(device), ClampNet(part, prior).to(device)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["ema"])
    ema.load_state_dict(net.state_dict())

    contact = Contact(part, stage["floor"], device)
    solver = ConstrainedSolver(net.pose, contact) if args.stage == "finetune" else None
    criterion = ClampLoss(net, PenetrationPenalty(contact), part.cfg.height_weight, solver)
    monitor = "val_median" if solver is None else "val_mean"

    samples = min(args.train_samples or len(train), len(train))
    total = samples // args.batch_size * args.epochs
    warmup = 300 if solver is None else max(1, min(300, total // 5))

    def schedule(step):
        cosine = 0.5 * (1 + math.cos(math.pi * min(1, step / total)))
        return min(1, (step + 1) / warmup) * (0.02 + 0.98 * cosine)

    weights = [p for name, p in net.named_parameters() if name != "logw"]
    groups = [dict(params=weights, factor=1), dict(params=[net.logw], factor=10, weight_decay=0)]
    optimizer = torch.optim.AdamW(groups, args.lr, weight_decay=1e-3)

    first, step, best = 0, 0, float("inf")
    last = args.out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        net.load_state_dict(state["net"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        first, step, best = state["epoch"], state["step"], state["best"]

    def log(**values):
        values = {k: round(v, 5) if isinstance(v, float) else v for k, v in values.items()}
        print(json.dumps(values), flush=True)
        with open(args.out / "log.jsonl", "a") as f:
            f.write(json.dumps(values) + "\n")

    log(epoch=first, **validate(ema, val_loader, contact, solver, device))
    for epoch in range(first, args.epochs):
        train.epoch = epoch
        start, history, skipped = time.time(), [], 0
        order = np.random.default_rng([args.seed, epoch, *stage["order_seed"]]).permutation(len(train))[:samples]
        for batch in DataLoader(Subset(train, order.tolist()), args.batch_size, drop_last=True, pin_memory=True, **loading):
            for group in optimizer.param_groups:
                group["lr"] = args.lr * group["factor"] * schedule(step)
            batch = to_device(batch, device)
            loss, info = criterion(net(batch["scan"], batch["scan_n"], batch["warp"]), batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            step += 1
            if torch.isfinite(norm):
                optimizer.step()
                decay = min(0.999, (step + 1) / (step + 10))
                with torch.no_grad():
                    for p, q in zip(ema.parameters(), net.parameters()):
                        p.lerp_(q, 1 - decay)
            else:
                skipped += 1
            history.append(info)

        result = validate(ema, val_loader, contact, solver, device)
        improved = result[monitor] < best
        best = min(best, result[monitor])
        state = dict(net=net.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict())
        save(state | dict(epoch=epoch + 1, step=step, best=best), last)
        if improved:
            save(dict(ema=ema.state_dict(), epoch=epoch + 1, part=args.part, val=result), args.out / "best.pt")
        average = {k: float(np.mean([h[k] for h in history])) for k in history[0]} if history else {}
        log(epoch=epoch + 1, minutes=(time.time() - start) / 60, skipped=skipped, **average, **result)


if __name__ == "__main__":
    main()
