"""Register one scan: CLAMP, followed by the downstream registration (R15A for the frame front, R16A for the temples).

    python scripts/register.py front scan.npy --checkpoint runs/front/best.pt --out result.npz

``scan.npy`` holds the part points (n, 3) in the network frame in mm, without the points on the fixture. ``--estimate-only``
stops after the estimate of CLAMP. The contents of the result file are listed in the README.
"""

import argparse

import numpy as np

from clamp.config import PARTS, PartData
from clamp.downstream import DownstreamRegistration
from clamp.metrics import accuracy
from clamp.pipeline import Clamp, mesh_frame_pose


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("scan")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fixture-warp", help=".npy file with the 10 coefficients of the measured fixture deflection")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="result.npz")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    points = np.load(args.scan)
    warp = np.load(args.fixture_warp) if args.fixture_warp else None
    estimate = Clamp(args.part, args.checkpoint, args.data, args.device).register(points, warp)
    output = {f"estimate_{k}": estimate[k] for k in ("R", "t", "c")} | dict(certified=estimate["certified"])
    output["estimate_mesh_frame_pose"] = mesh_frame_pose(estimate["R"], estimate["t"])
    print("CLAMP estimate: certified" if estimate["certified"] else "CLAMP estimate: not certified")

    if not args.estimate_only:
        downstream = DownstreamRegistration(PartData(args.part, args.data), args.device)
        result = downstream.register(points, estimate["R"], estimate["t"], estimate["c"], warp)
        error = accuracy(**downstream.errors(points, result))
        output |= result | error
        print(f"downstream registration: {'success' if result['success'] else 'failed'} ({result['stop']})")
        excess = max(result["excess_vertices"], result["excess_faces"])
        print(f"  {result['iterations']} iterations, excess depth {excess:.4f} mm")
        print(f"  RMSE {error['correspondence_rmse']:.4f} mm over {error['correspondence_rate']:.1%} of the points")
    np.savez(args.out, **output)


if __name__ == "__main__":
    main()
