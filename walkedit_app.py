"""Compatibility entry point for walkedit.api."""

import argparse
from pathlib import Path

from walkedit.api import create_app

__all__ = ["create_app"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the local WalkEdit chat workspace."
    )
    parser.add_argument("--port", type=int, default=7863)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--motion", type=Path)
    inputs.add_argument(
        "--demo",
        action="store_true",
        help="Edit the bundled ACCAD skeleton without SMPL-X.",
    )
    parser.add_argument("--body-model", type=Path)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(
        create_app(args.motion, args.body_model, demo=args.demo),
        host="127.0.0.1",
        port=args.port,
    )
