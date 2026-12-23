"""Reproduce the sample's gait statistics from the credited ACCAD ZIP."""

import json
from pathlib import Path

import numpy as np

from preview_walk import FPS, joint_positions, load_clip
from walkedit.generation import STATS, fit_statistics


def main():
    clip, clock = load_clip(Path("data/accad-quickwalk.zip"))
    times = np.arange(0, clock[-1], 1 / FPS)
    poses, _ = joint_positions(clip, clock, times)
    poses /= 100
    # Compute phase before masking so derivatives never cross a cut.
    speed = np.linalg.norm(np.gradient(poses[:, 0, [0, 2]], axis=0), axis=1) * FPS
    training = ((times < 1.9) | (times > 6.1)) & (speed > 0.08)
    stats = fit_statistics(poses, FPS, training)
    stats["frames"] = int(training.sum())
    STATS.write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
