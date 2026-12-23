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
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--body-model", type=Path)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(
        create_app(args.motion, args.body_model), host="127.0.0.1", port=args.port
    )
