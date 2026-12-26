"""Compare CLAMP with the conventional method, from the files written by scripts/evaluate_registration.py.

    python scripts/compare_methods.py results/front.jsonl results/left.jsonl results/right.jsonl

Means and standard deviations of the errors and iterations are taken over the scans that a method registered successfully, and
those of the time over all scans. The paired differences use the scans that both methods registered successfully (time: all
scans). Tests: two-sided Wilcoxon signed-rank test, exact McNemar test for the success rate, Holm correction over all tests.
"""

import argparse
import json

import numpy as np

from clamp.metrics import compare_success, compare_values, holm

METRICS = {  # name in the file: title, factor, decimals
    "correspondence_rmse": ("Correspondence RMSE (mm)", 1, 4),
    "overall_rmse": ("Overall RMSE (mm)", 1, 4),
    "correspondence_rate": ("Correspondence rate (%)", 100, 2),
    "iterations": ("Iterations", 1, 1),
    "seconds": ("Time (s)", 1, 1),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    parts = {}
    for file in args.files:
        for row in map(json.loads, open(file)):
            if "clamp" in row and "conventional" in row:
                parts.setdefault(row["part"], {})[row["sample"]] = row

    table = []
    for part, rows in parts.items():
        a, b = ([r[name] for r in rows.values()] for name in ("conventional", "clamp"))
        ok_a, ok_b = (np.array([r["success"] for r in v]) for v in (a, b))
        for key, (title, factor, digits) in METRICS.items():
            x, y = (factor * np.array([r[key] for r in v], float) for v in (a, b))
            use_a, use_b = (np.ones(len(x), bool),) * 2 if key == "seconds" else (ok_a, ok_b)
            pair = use_a & use_b
            show = lambda v: f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else "-"
            summary = [show(x[use_a]), show(y[use_b])]
            if pair.sum() > 1:
                d = compare_values(x[pair], y[pair])
                interval = "{difference:+.{n}f} [{low:+.{n}f}, {high:+.{n}f}]".format(**d, n=digits)
                table.append([part, len(rows), title, *summary, interval, d["p"]])
            else:
                table.append([part, len(rows), title, *summary, "-", 1.0])
        rates = [f"{100 * ok.mean():.1f}" for ok in (ok_a, ok_b)]
        difference = f"{100 * (ok_b.mean() - ok_a.mean()):+.1f}"
        table.append([part, len(rows), "Success (%)", *rates, difference, compare_success(ok_a, ok_b)])

    print("| Part | Scans | Metric | Conventional | CLAMP | Difference [95% CI] | p (Holm) |\n|---|---|---|---|---|---|---|")
    for row, p in zip(table, holm([row[-1] for row in table])):
        print("| " + " | ".join(map(str, row[:-1])) + f" | {'<0.001' if p < 0.001 else f'{p:.3f}'} |")


if __name__ == "__main__":
    main()
