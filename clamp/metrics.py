"""Accuracy of a registration and paired statistical comparison of two methods."""

import numpy as np
from scipy.stats import binomtest, wilcoxon

CORRESPONDENCE = 0.3  # mm, points closer than this to the surface count as correspondences
CLIP = 3.0  # mm, limit of a single error in the overall RMSE


def accuracy(plane, dist):
    """Point-to-plane errors and distances of the verification points -> RMSE over the correspondences, RMSE over all
    points (mm) and the proportion of correspondences"""
    near = dist <= CORRESPONDENCE
    return dict(
        correspondence_rmse=float(np.sqrt(np.mean(plane[near] ** 2))) if near.any() else float("nan"),
        overall_rmse=float(np.sqrt(np.mean(np.clip(plane, -CLIP, CLIP) ** 2))),
        correspondence_rate=float(near.mean()),
    )


def compare_values(a, b, resamples=10_000, seed=0):
    """Paired samples -> mean of b - a, its 95% bootstrap confidence interval, and p of the two-sided Wilcoxon test"""
    d = np.asarray(b, float) - np.asarray(a, float)
    if not d.any():
        return dict(difference=0.0, low=0.0, high=0.0, p=1.0)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(resamples)])
    low, high = np.quantile(means, [0.025, 0.975])
    return dict(difference=d.mean(), low=low, high=high, p=wilcoxon(d).pvalue)


def compare_success(a, b):
    """p of the exact McNemar test for paired success flags"""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    return binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0


def holm(p):
    """Holm correction for multiple comparisons"""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1.0)
    return out
