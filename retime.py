"""Compatibility entry point for walkedit.motion."""

import argparse
from pathlib import Path

from walkedit.motion import retime_gvhmr
from walkedit.timing import interpolate, source_times

__all__ = ["source_times", "interpolate", "retime_gvhmr"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retime world-space SMPL-X motion.")
    parser.add_argument(
        "source",
        type=Path,
        help="A .pt with smpl_params_global, such as hmr4d_results.pt",
    )
    parser.add_argument("output", type=Path, help="Output .pt with edited world motion")
    parser.add_argument("--speed", type=float, default=1.5)
    parser.add_argument("--start", type=float, help="Start of edit in source seconds")
    parser.add_argument("--end", type=float, help="End of edit in source seconds")
    parser.add_argument(
        "--transition",
        type=float,
        default=0,
        help="Smooth ramp length at each interval edge, in source seconds",
    )
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Use a different path for the edited motion.")
    retime_gvhmr(
        args.source, args.output, args.speed, args.start, args.end, args.transition
    )
