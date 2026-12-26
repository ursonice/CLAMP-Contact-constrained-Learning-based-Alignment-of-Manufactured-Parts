"""Register one scan.

    python scripts/register.py front scan.npy --checkpoint runs/front/best.pt --out result.npz

``scan.npy`` holds the part points (n, 3) in the network frame in mm, without the points on the fixture.
"""

import argparse

import numpy as np

from clamp.config import PARTS
from clamp.pipeline import Clamp, mesh_frame_pose


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("scan")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fixture-warp", help=".npy file with the 10 coefficients of the measured fixture deflection")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="result.npz")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    warp = np.load(args.fixture_warp) if args.fixture_warp else None
    result = Clamp(args.part, args.checkpoint, args.data, args.device).register(np.load(args.scan), warp)
    np.savez(args.out, **result, mesh_frame_pose=mesh_frame_pose(result["R"], result["t"]))
    print(np.array2string(result["R"], precision=6), result["t"].round(4), "certified:", result["certified"])


if __name__ == "__main__":
    main()
