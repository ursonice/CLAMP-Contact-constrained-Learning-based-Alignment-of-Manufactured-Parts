"""Pack simulated shards into ``labels.npz`` and ``points.npy``, and build the three-axis targets of the temples.

    python scripts/prepare_dataset.py left --shards path/to/shards --data data

Every ``shard_*.npz`` holds n samples (network frame, mm):
    scan (n, m, 3), scan_src (n, m)   points and their source; -2 marks points on the fixture, which are removed
    R (n, 3, 3), t (n, 3), c (n, K)   pose and vertical deformation before the contact with the fixture is resolved
    cad_idx (n, p), cad_def (n, p, 3) temples only: CAD point indices and their final positions, contact included

For the temples the contact moves the surface sideways as well. The displacement between ``cad_def`` and the surface given by
R, t, c is therefore fitted with one spline per axis, which gives c = [c_x, c_y, c_z] (3 K values); R and t stay unchanged.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from clamp.config import PARTS, PartData
from clamp.deformation import Deformation

FIXTURE = -2
RIDGE = 1e-2


def three_axis_coefficients(R, t, c, index, surface, C, B):
    """One sample. C (N, 3), B (N, K): CAD points and spline basis."""
    b, q = B[index], C[index].copy()
    q[:, 2] += b @ c
    u = (surface - (q @ R.T + t)) @ R
    e = np.linalg.solve(b.T @ b + RIDGE * np.eye(b.shape[1]), b.T @ u)
    return np.concatenate([e[:, 0], e[:, 1], c + e[:, 2]])


def read_shard(path, basis):
    z = np.load(path)
    keep = z["scan_src"] != FIXTURE
    R, t, c = (z[k].astype(float) for k in ("R", "t", "c"))
    if basis is not None:
        index, surface = z["cad_idx"], z["cad_def"].astype(float)
        c = np.stack([three_axis_coefficients(R[i], t[i], c[i], index[i], surface[i], *basis) for i in range(len(R))])
    return z["scan"][keep].astype(np.float32), keep.sum(1), R, t, c


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--shards", required=True, help="folder with shard_*.npz")
    parser.add_argument("--data", default="data")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    basis = None
    if len(PARTS[args.part].directions) == 3:
        part = PartData(args.part, args.data)
        C = part.cad_points
        basis = C, Deformation(part.grid, part.cfg.directions).basis(torch.from_numpy(C)).numpy()

    shards = sorted(Path(args.shards).glob("shard_*.npz"))
    if not shards:
        parser.error(f"no shard_*.npz in {args.shards}")
    with ProcessPoolExecutor(args.workers) as pool:
        points, count, R, t, c = zip(*pool.map(partial(read_shard, basis=basis), shards))
    out = Path(args.data) / args.part
    out.mkdir(parents=True, exist_ok=True)
    offsets = np.r_[0, np.cumsum(np.concatenate(count))]
    np.save(out / "points.npy", np.concatenate(points))
    np.savez(out / "labels.npz", R=np.concatenate(R), t=np.concatenate(t), c=np.concatenate(c), offsets=offsets)
    print(f"{args.part}: {len(offsets) - 1} samples, {offsets[-1]} points")


if __name__ == "__main__":
    main()
