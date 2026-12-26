"""Data set of synthetic scans and the preparation of a scan for the network."""

from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

SPLITS = {"train": (0, 8500), "val": (8500, 9000), "test": (9000, 10000)}
SPLIT_SEED = {"train": 0, "val": 1, "test": 2}
MAX_POINTS = 15000


def estimate_normals(P, k=16):
    """Normals from the k nearest neighbours, oriented upwards, i.e. towards the camera."""
    _, i = cKDTree(P).query(P, k=k)
    X = P[i] - P[i].mean(1, keepdims=True)
    n = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))[1][:, :, 0]
    n[n[:, 2] < 0] *= -1
    return n.astype(np.float32)


def network_input(P, rng, max_points=MAX_POINTS):
    """Part points of a scan (n, 3) in the network frame -> at most ``max_points`` random points and their normals."""
    P = P[rng.permutation(len(P))[:max_points]].astype(np.float32)
    return P, estimate_normals(P)


def checkerboard(P, rng, size=10.0):
    """Randomly placed checkerboard in the fixture plane. The points on one colour are the network input; the others are
    left out so that they can be used to verify the result."""
    o = rng.uniform(0, 2 * size, 2)
    cell = np.floor((P[:, 0] + o[0]) / size) + np.floor((P[:, 1] + o[1]) / size)
    return cell.astype(int) % 2 == rng.integers(2)


class ScanDataset(torch.utils.data.Dataset):
    """Reads ``labels.npz`` (R, t, c, offsets, optionally fixture_warp) and ``points.npy``. See docs/DATA_FORMAT.md."""

    def __init__(self, part, split, root="data", seed=0):
        self.dir, self.split, self.seed = Path(root) / part, split, seed
        self.start, self.stop = SPLITS[split]
        self.epoch = 0  # set by the training loop; changes the checkerboard and the point selection
        labels = np.load(self.dir / "labels.npz")
        self.offsets = labels["offsets"]
        if len(self.offsets) <= self.stop:
            raise ValueError(f"split '{split}' needs {self.stop} samples, {self.dir} has {len(self.offsets) - 1}")
        self.R, self.t, self.c = (labels[k][self.start : self.stop].astype(float) for k in ("R", "t", "c"))
        n = len(self)
        self.warp = labels["fixture_warp"][self.start : self.stop] if "fixture_warp" in labels else np.zeros((n, 10))
        self._points = None

    def __len__(self):
        return self.stop - self.start

    def points(self, i):
        """-> points for the network, points left out for verification, random generator"""
        if self._points is None:  # opened in the worker process
            self._points = np.load(self.dir / "points.npy", mmap_mode="r")
        epoch = self.epoch if self.split == "train" else 0
        rng = np.random.default_rng([self.seed, epoch, i, SPLIT_SEED[self.split]])
        j = self.start + i
        P = np.array(self._points[self.offsets[j] : self.offsets[j + 1]], float)
        used = checkerboard(P, rng)
        return P[used], P[~used], rng

    def __getitem__(self, i):
        P, _, rng = self.points(i)
        P, n = network_input(P, rng)
        item = dict(scan=torch.from_numpy(P), scan_n=torch.from_numpy(n))
        for k in ("R", "t", "c", "warp"):
            item[k] = torch.from_numpy(np.array(getattr(self, k)[i], dtype=np.float64))
        return item


def collate(items):
    """Scans have different sizes and stay in lists; the other entries are stacked."""
    lists = ("scan", "scan_n")
    return {k: [x[k] for x in items] if k in lists else torch.stack([x[k] for x in items]) for k in items[0]}


def to_device(batch, device):
    move = lambda v: v.to(device, non_blocking=True)
    return {k: [move(x) for x in v] if isinstance(v, list) else move(v) for k, v in batch.items()}


def init_worker(_):
    torch.set_num_threads(1)
