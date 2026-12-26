"""Register the scans of a split with CLAMP and with the conventional method, and measure the errors.

    python scripts/evaluate_registration.py front --checkpoint runs/front/best.pt --out results/front.jsonl

Both methods end with the same downstream registration (R15A for the frame front, R16A for the temples). Half of the points of
a scan, chosen in a checkerboard pattern, are used for the registration and the other half for the errors. One line per scan
is added to the output file. Scans that are already in it are skipped, so the same command continues an interrupted run.
``scripts/compare_methods.py`` turns the files into a table.
"""

import argparse
import json
import time
from pathlib import Path

from clamp.config import PARTS, PartData
from clamp.conventional import ConventionalMethod
from clamp.data import SPLITS, ScanDataset
from clamp.downstream import DownstreamRegistration
from clamp.metrics import accuracy
from clamp.pipeline import Clamp

OUTCOME = ("success", "converged", "feasible", "stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--checkpoint", help="not needed with --method conventional")
    parser.add_argument("--method", choices=("both", "clamp", "conventional"), default="both")
    parser.add_argument("--data", default="data")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--first", type=int, default=0, help="first sample of the split")
    parser.add_argument("--samples", type=int, help="number of samples, by default all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.method != "conventional" and not args.checkpoint:
        parser.error("--checkpoint is required")

    dataset = ScanDataset(args.part, args.split, args.data)
    part = PartData(args.part, args.data)
    downstream = DownstreamRegistration(part, args.device)
    conventional = ConventionalMethod(part, downstream)
    clamp = Clamp(args.part, args.checkpoint, args.data, args.device) if args.method != "conventional" else None

    def run_clamp(points, warp):
        begin = time.perf_counter()
        estimate = clamp.register(points, warp)
        result = downstream.register(points, estimate["R"], estimate["t"], estimate["c"], warp)
        seconds = time.perf_counter() - begin
        return result, dict(iterations=result["iterations"], seconds=seconds, certified=estimate["certified"])

    def run_conventional(points, warp):
        out = conventional.register(points, warp)
        iterations = sum(r["iterations"] for r in out["starts"].values())
        return out["starts"][out["best"]], dict(iterations=iterations, seconds=out["seconds"], start=out["best"])

    methods = dict(conventional=run_conventional, clamp=run_clamp)
    if args.method != "both":
        methods = {args.method: methods[args.method]}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["sample"] for line in args.out.open()} if args.out.exists() else set()
    last = len(dataset) if args.samples is None else min(args.first + args.samples, len(dataset))
    todo = [i for i in range(args.first, last) if i not in done]
    for i in todo[:1]:  # the first call loads and compiles code; it is repeated below for the time measurement
        for run in methods.values():
            run(dataset.points(i)[0], dataset.warp[i])
    for i in todo:
        points, verification, _ = dataset.points(i)
        row = dict(part=args.part, sample=i)
        for name, run in methods.items():
            result, info = run(points, dataset.warp[i])
            errors = accuracy(**downstream.errors(verification, result))
            row[name] = info | {k: result[k] for k in OUTCOME} | errors
        with args.out.open("a") as file:
            file.write(json.dumps(row) + "\n")
        text = [
            f"{name}: {'ok' if r['success'] else 'failed'}, RMSE {r['correspondence_rmse']:.4f} mm, "
            f"{r['iterations']} iterations, {r['seconds']:.1f} s"
            for name, r in row.items()
            if name in methods
        ]
        print(f"{args.part} {i}  " + "  |  ".join(text), flush=True)


if __name__ == "__main__":
    main()
