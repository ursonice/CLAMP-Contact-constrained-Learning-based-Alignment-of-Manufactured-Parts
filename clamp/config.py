"""Part settings, coordinate frames and input files.

Two frames are used. Both are attached to the fixture and share the origin.

* network frame: ``z`` is the height above the fixture plate. Labels, scans, the network and the solvers use it.
* mesh frame: ``y`` is the height. Meshes and signed distances use it.

A row vector is converted by ``X_mesh = X_net @ AXES``, i.e. ``(x, y, z) -> (x, z, -y)``.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

AXES = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

PRETRAIN_FLOOR = 0.02  # mm, tolerance floor of the soft penalty during pre-training
CONTACT_FLOOR = 0.1  # mm, tolerance floor during fine-tuning, inference and certification
CHECK_EPS = 0.005  # mm, numerical threshold of the contact checks


@dataclass(frozen=True)
class PartConfig:
    name: str
    directions: tuple  # displacement directions of the deformation field in the network frame (0 = x, 1 = y, 2 = z)
    height_weight: float  # weight of the squared height error in the surface loss


PARTS = {
    "front": PartConfig("front", (2,), 3.0),
    "left": PartConfig("left", (0, 1, 2), 1.0),
    "right": PartConfig("right", (0, 1, 2), 1.0),
}


class PartData:
    """Static inputs of one part. See docs/DATA_FORMAT.md for the files."""

    def __init__(self, part, root="data"):
        self.cfg = PARTS[part]
        self.name = part
        self.dir = Path(root) / part

        mesh = np.load(self.dir / "meshes.npz")
        self.part_vertices = mesh["part_vertices"].astype(float)
        self.part_faces = mesh["part_faces"]
        self.fixture_vertices = mesh["fixture_vertices"].astype(float)
        self.fixture_faces = mesh["fixture_faces"]

        cad = np.load(self.dir / "cad_points.npz")
        self.cad_points = cad["points"].astype(float)
        self.cad_normals = cad["normals"]

        grid = np.load(self.dir / "grid.npz")
        self.grid = {k: float(grid[k]) for k in ("h", "x0", "z0")} | {k: int(grid[k]) for k in ("nx", "nz")}

    @property
    def n_basis(self):
        return self.grid["nx"] * self.grid["nz"]

    @property
    def n_coef(self):
        return self.n_basis * len(self.cfg.directions)

    def fixture_sdf(self):
        path = self.dir / "fixture_sdf.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run scripts/prepare_fixture_sdf.py {self.name}")
        return np.load(path)
