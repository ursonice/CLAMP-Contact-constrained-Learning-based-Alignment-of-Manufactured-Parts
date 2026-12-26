# Data format

The scans, CAD models and trained weights of the paper are not part of this repository. This page describes the files the code
expects, so that it can be used with other parts and fixtures.

All lengths are in mm. Two frames are used; both are attached to the fixture and share the origin.

| Frame | Height axis | Used for |
|---|---|---|
| network | `z` | labels, scans, network, solvers |
| mesh | `y` | meshes, spline grid, signed distances |

`X_mesh = X_net @ AXES`, i.e. `(x, y, z) -> (x, z, -y)`.

## Folder

```
data/<part>/            part = front, left or right
    meshes.npz          CAD meshes
    cad_points.npz      surface points of the part
    grid.npz            spline grid of the deformation field
    fixture_sdf.npz     written by scripts/prepare_fixture_sdf.py
    labels.npz          written by scripts/prepare_dataset.py
    points.npy          written by scripts/prepare_dataset.py
```

## Static inputs

**meshes.npz** (mesh frame): `part_vertices (V, 3)`, `part_faces (F, 3)`, `fixture_vertices`, `fixture_faces`. The part is in its
design position in the fixture. Both meshes must be closed, because the sign of the distance tells inside from outside. Where the
two CAD models overlap in the design position, the overlap depth is used as the local contact tolerance. Faces without area
have no normal; a downstream registration that starts with a scan point next to one fails.

**cad_points.npz** (network frame): `points (N, 3)`, about 18,000 points on the surface that faces the camera,
and `normals (N, 3)`.

**grid.npz**: uniform cubic B-spline grid in the fixture plane: spacing `h`, origin `x0`, `z0`, and the numbers of control points
`nx`, `nz`. With `K = nx * nz`, a displacement field has `K` coefficients per direction, stored as `c[ix * nz + iz]`.
The mesh-frame `z` of the grid is `-y` in the network frame.

## Labels

A point `x` of the CAD model is placed at

```
y(x) = R [x + w(x; c)] + t
```

in the network frame. The front frame uses a vertical displacement only (`c` has `K` values). The temples use all three directions,
`c = [c_x, c_y, c_z]` with `3 K` values. The directions of each part are set in `clamp/config.py`.

**labels.npz**: `R (n, 3, 3)`, `t (n, 3)`, `c (n, D K)`, `offsets (n + 1)` and optionally `fixture_warp (n, 10)`.

**points.npy**: `float32 (total, 3)`, the part points of all scans in the network frame. Scan `i` is
`points[offsets[i]:offsets[i + 1]]`. Points on the fixture are already removed.

`fixture_warp` describes a small measured deflection of the fixture plate, added to the height as a cubic polynomial of the plane
coordinates (`WARP_TERMS` in `clamp/geometry.py`). It is zero for the synthetic data.

The splits are fixed in `clamp/data.py`: samples 0-8499 for training, 8500-8999 for validation and 9000-9999 for testing.

## Raw shards

`scripts/prepare_dataset.py` reads simulated scans from `shard_*.npz` files; its docstring lists the arrays. For the temples it also
turns the vertical deformation and the contact displacement of the simulated surface into three-axis coefficients.
