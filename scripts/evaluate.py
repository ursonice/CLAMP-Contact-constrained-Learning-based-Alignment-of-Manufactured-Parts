"""Evaluate a checkpoint on a split of the synthetic data.

python scripts/evaluate.py front --checkpoint runs/front/best.pt --out results/front.npz
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from clamp.config import CHECK_EPS, PARTS
from clamp.data import SPLITS, ScanDataset, collate, init_worker, to_device
from clamp.losses import surface_error
from clamp.pipeline import Clamp


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--samples", type=int, help="use only the first samples")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, help="write the results of every sample to this .npz file")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    dataset = ScanDataset(args.part, args.split, args.data)
    subset = Subset(dataset, range(min(args.samples or len(dataset), len(dataset))))
    loader = DataLoader(subset, args.batch_size, num_workers=args.workers, collate_fn=collate, worker_init_fn=init_worker)
    clamp = Clamp(args.part, args.checkpoint, args.data, args.device)
    net, contact = clamp.net, clamp.contact
    index = torch.arange(0, len(net.C), 3, device=args.device)

    rows = []
    for batch in loader:
        batch = to_device(batch, args.device)
        label, w = (batch["R"], batch["t"], batch["c"]), batch["warp"]
        out = clamp.predict(batch["scan"], batch["scan_n"], w)
        row = dict(certified=out["certified"], certified_first=out["certified_first"])
        for name, z in (("", out["z"]), ("_unconstrained", out["z_unconstrained"])):
            pose = net.pose.decode(z)
            row["error" + name] = surface_error(net, z, label, index)
            row["excess" + name] = contact.excess(*pose, w)
            row.update({k + name: v for k, v in zip("Rtc", pose)})
        rows.append({k: v.cpu().numpy() for k, v in row.items()})
    result = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}

    print(f"{args.part}, {args.split}, {len(result['error'])} samples")
    for title, name in (("without constraints", "_unconstrained"), ("constrained", "")):
        error, deep = result["error" + name], result["excess" + name] > CHECK_EPS
        rmse = f"surface RMSE {error.mean():.4f} mm (median {np.median(error):.4f})"
        print(f"  {title:20s} {rmse}, penetrating {deep.mean():.1%}")
    print(f"  certified on the whole surface: {result['certified'].mean():.1%}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, **result)


if __name__ == "__main__":
    main()
