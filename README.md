# CLAMP: Contact-constrained Learning-based Alignment of Manufactured Parts

CLAMP is a transformer-based non-rigid registration method for smart-glasses assembly. It jointly estimates pose and deformation from depth-camera point clouds under fixture-contact constraints, providing a single initial estimate for downstream registration and robotic adhesive dispensing.

This repository contains the network and its solvers, the downstream registration (R15A and R16A), the conventional method used for comparison, and the code for training, inference and evaluation.

## Method

1. **Network** (`clamp/network.py`). A KPConv encoder describes the scan and the CAD model. Global self- and cross-attention with 3D rotary position encoding is followed by a coarse and a fine local attention stage. Each stage predicts a displacement, a 3 x 3 precision matrix and a visibility for every CAD keypoint.
2. **Pose-bend solver** (`clamp/pose.py`). A differentiable Gauss-Newton solver turns these predictions into a rigid pose `R, t` and the coefficients `c` of a cubic B-spline deformation field, with a prior learned from the training labels.
3. **Constrained solver** (`clamp/constrained.py`, `clamp/qp.py`). Sequential quadratic programming solves the same problem under hard contact constraints between part and fixture, checked in both directions. Gradients are obtained by implicit differentiation, so the network is trained through the solver.
4. **Certification** (`clamp/certify.py`). A Lipschitz bound with adaptive subdivision shows that the penetration tolerance holds on the whole part surface, not only at check points.

5. **Downstream registration** (`clamp/downstream.py`). It starts from the estimate and refines the rigid pose and the residual deformation on the distances between the scan and the CAD surface, under the same contact constraints. The deformation is penalised relative to the predicted shape. **R15A** (frame front) deforms the part along the height axis only, **R16A** (temples) along all three axes.

The **conventional method** (`clamp/conventional.py`) uses no network. A rigid registration from 19 poses is followed by the same downstream registration from three starting poses, with the undeformed CAD model as the reference shape.

Training has two stages: pre-training with a soft penetration penalty (`clamp/penalty.py`) and fine-tuning through the constrained solver.

## Installation

Python 3.10 or later and an NVIDIA GPU with CUDA are required.

```bash
git clone https://github.com/ursonice/CLAMP-Contact-constrained-Learning-based-Alignment-of-Manufactured-Parts.git
cd CLAMP-Contact-constrained-Learning-based-Alignment-of-Manufactured-Parts
pip install -e .
```

The code was tested with PyTorch 2.7.1, NumPy 1.26, SciPy 1.15 and NVIDIA Warp 1.19.

## Data

The scans and CAD models are proprietary and are not included. The trained weights are not included either, because they contain CAD data. [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) describes the expected files. With the CAD meshes, CAD points and spline grid of a part in `data/<part>/`, prepare the remaining files:

```bash
python scripts/prepare_fixture_sdf.py front
python scripts/prepare_dataset.py front --shards path/to/shards
```

`<part>` is `front`, `left` or `right`. One model is trained per part.

## Training

```bash
python scripts/train.py front --stage pretrain --out runs/front_pretrain
python scripts/train.py front --stage finetune --init runs/front_pretrain/best.pt --out runs/front
```

`best.pt` holds the averaged weights of the epoch with the lowest validation error, `last.pt` the state after the last epoch. Repeating a command resumes from `last.pt`. By default, pre-training runs for 20 epochs and fine-tuning for 10; `--epochs` changes this.

## Registration of a scan

```bash
python scripts/register.py front scan.npy --checkpoint runs/front/best.pt --out result.npz
```

`scan.npy` holds the part points `(n, 3)` of one scan in the fixture frame. The command runs CLAMP and the downstream registration; `--estimate-only` stops after CLAMP. The result file contains:

| Name | Content |
|---|---|
| `estimate_R`, `estimate_t`, `estimate_c`, `certified` | estimate of CLAMP, and whether the certification passed |
| `estimate_mesh_frame_pose` | the estimated pose as a 4 x 4 matrix in the mesh frame |
| `R`, `t`, `c_reference`, `c` | registered pose, reference shape and residual deformation |
| `vertices` | vertices of the registered CAD model in the fixture |
| `success`, `converged`, `feasible`, `stop`, `iterations` | outcome of the registration |
| `excess_vertices`, `excess_faces` | largest penetration beyond the tolerance (mm) |
| `correspondence_rmse`, `overall_rmse`, `correspondence_rate` | error of the scan points |

From Python:

```python
from clamp.config import PartData
from clamp.downstream import DownstreamRegistration
from clamp.pipeline import Clamp

model = Clamp("front", "runs/front/best.pt")
downstream = DownstreamRegistration(PartData("front"))

estimate = model.register(points)  # dict with R, t, c, certified
result = downstream.register(points, estimate["R"], estimate["t"], estimate["c"])
```

## Evaluation

Accuracy of the network and the constrained solver against the labels of the synthetic data:

```bash
python scripts/evaluate.py front --checkpoint runs/front/best.pt --out results/front.npz
```

Final registration with CLAMP and with the conventional method, and the comparison of the two:

```bash
python scripts/evaluate_registration.py front --checkpoint runs/front/best.pt --out results/front.jsonl
python scripts/compare_methods.py results/front.jsonl results/left.jsonl results/right.jsonl
```

The first command registers every scan of the test split with both methods and measures the errors at verification points that were not used for the registration. `--samples 20` limits it to the first 20 scans, and `--method conventional` needs no checkpoint. The second command prints the correspondence RMSE, overall RMSE, correspondence rate, number of iterations, time and success rate, with paired differences, confidence intervals and corrected p values.

The time of the conventional method is that of the rigid registration plus the longest of the three starts, because the starts can run in parallel. The times in the paper were measured with another implementation of the same algorithms and are not directly comparable.

## Repository structure

```
clamp/
    config.py       part settings, coordinate frames, input files
    geometry.py     signed distances to meshes, fixture deflection
    bspline.py      cubic B-spline basis
    deformation.py  displacement field and its inverse
    contact.py      contact check points and tolerances
    network.py      network
    pose.py         pose-bend solver and prior
    penalty.py      soft penetration penalty
    qp.py           quadratic programs
    constrained.py  constrained solver with implicit gradients
    certify.py      surface-wide certification
    losses.py       training losses
    data.py         data set and scan preparation
    pipeline.py     inference with the network and the constrained solver
    surface.py      closest points on a moving mesh
    downstream.py   downstream registration R15A and R16A
    conventional.py conventional method with multiple starts
    metrics.py      registration errors and statistical tests
scripts/            data preparation, training, registration, evaluation
docs/               data format
```
