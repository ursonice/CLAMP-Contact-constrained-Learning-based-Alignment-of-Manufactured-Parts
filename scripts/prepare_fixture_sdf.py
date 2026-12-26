"""Store the signed distance to the fixture around the part on a 0.5 mm grid.

The network reads it as an input feature of the scan points; contact is always checked against the meshes.

    python scripts/prepare_fixture_sdf.py front --data data
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from clamp.config import AXES, PARTS
from clamp.geometry import SignedDistance, weld

STEP, BORDER, FAR = 0.5, 6.0, 8.0  # mm


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--data", default="data")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    folder = Path(args.data) / args.part
    mesh = np.load(folder / "meshes.npz")
    V, T = weld(mesh["fixture_vertices"].astype(float), mesh["fixture_faces"])
    distance = SignedDistance(V, T, args.device)

    X = mesh["part_vertices"].astype(float) @ AXES.T  # network frame
    lo, hi = X.min(0) - BORDER, X.max(0) + BORDER
    n = np.ceil((hi - lo) / STEP).astype(int) + 1
    axes = [lo[i] + STEP * np.arange(n[i]) for i in range(3)]
    s = np.empty(n, np.float16)
    for i, x in enumerate(axes[0]):
        G = np.stack(np.meshgrid([x], axes[1], axes[2], indexing="ij"), -1).reshape(-1, 3)
        s[i] = distance(torch.from_numpy(G @ AXES).to(args.device), FAR)[0].cpu().numpy().reshape(n[1:])
    np.savez(folder / "fixture_sdf.npz", s=s, lo=lo, h=STEP)
    print(f"{args.part}: grid {tuple(n)} written to {folder / 'fixture_sdf.npz'}")


if __name__ == "__main__":
    main()
