"""Editable ACCAD sample for testing command interpretation without body models."""

import json
from pathlib import Path

import numpy as np

from .storage import write_json
from .timing import interpolate, source_times
from .viewer import write_tracks

SAMPLE = Path(__file__).resolve().parents[1] / "web/walk-demo.json"


def sample_info():
    data = json.loads(SAMPLE.read_text(encoding="utf-8"))
    frames, fps = len(data["original"]), data["fps"]
    return {
        "frames": frames,
        "fps": fps,
        "seconds": frames / fps,
        "span": (frames - 1) / fps,
        "sample": True,
    }


def render_sample(destination, plan):
    data = json.loads(SAMPLE.read_text(encoding="utf-8"))
    original = np.asarray(data["original"])
    fps = data["fps"]
    times = source_times(len(original), fps, fps, **plan)
    edited = interpolate(original, np.arange(len(original)) / fps, times)
    write_tracks(
        destination / "joints.json",
        original,
        edited,
        data["parents"],
        fps,
        head=data["head"],
        toes=data["contact"]["toes"],
        source_times=times,
    )
    result = {
        "plan": plan,
        "viewer": True,
        "sample": True,
        "edited_frames": len(times),
        "edited_seconds": len(times) / fps,
        "output_fps": fps,
        "source_times": times.tolist(),
    }
    write_json(destination / "edit.json", result)
    return result
