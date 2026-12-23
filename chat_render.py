"""Compatibility entry point for walkedit.rendering."""

import argparse
import json
from pathlib import Path

from walkedit.rendering import render_edit

__all__ = ["render_edit"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("body_model", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plan = json.loads((args.destination / "request.json").read_text(encoding="utf-8"))
    render_edit(args.source, args.body_model, args.destination, plan)
