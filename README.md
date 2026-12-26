# CLAMP: Contact-constrained Learning-based Alignment of Manufactured Parts

CLAMP is a transformer-based non-rigid registration method for smart-glasses assembly. It jointly estimates pose and deformation from depth-camera point clouds under fixture-contact constraints, providing a single initial estimate for downstream registration and robotic adhesive dispensing.

This repository contains the network, the solvers, and the training and inference code.

## Method

1. **Network** (`clamp/network.py`). A KPConv encoder describes the scan and the CAD model. Global self- and cross-attention with 3D rotary position encoding is followed by a coarse and a fine local attention stage. Each stage predicts a displacement, a 3 x 3 precision matrix and a visibility for every CAD keypoint.
2. **Pose-bend solver** (`clamp/pose.py`). A differentiable Gauss-Newton solver turns these predictions into a rigid pose `R, t` and the coefficients `c` of a cubic B-spline deformation field, with a prior learned from the training labels.
3. **Constrained solver** (`clamp/constrained.py`, `clamp/qp.py`). Sequential quadratic programming solves the same problem under hard contact constraints between part and fixture, checked in both directions. Gradients are obtained by implicit differentiation, so the network is trained through the solver.
4. **Certification** (`clamp/certify.py`). A Lipschitz bound with adaptive subdivision shows that the penetration tolerance holds on the whole part surface, not only at check points.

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

## Evaluation and inference

```bash
python scripts/evaluate.py front --checkpoint runs/front/best.pt --out results/front.npz
python scripts/register.py front scan.npy --checkpoint runs/front/best.pt --out result.npz
```

`scan.npy` holds the part points `(n, 3)` of one scan in the fixture frame. The result contains `R`, `t`, `c`, whether the certification passed, and the pose as a 4 x 4 matrix for a downstream registration. From Python:

```python
from clamp.pipeline import Clamp

model = Clamp("front", "runs/front/best.pt")
result = model.register(points)  # dict with R, t, c, certified
```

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
    pipeline.py     inference
scripts/            data preparation, training, evaluation, registration
docs/               data format
```

The downstream registration that uses the estimate as its starting point is a separate system and is not part of this repository.
