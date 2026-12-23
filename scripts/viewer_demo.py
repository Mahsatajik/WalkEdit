"""Generate a derived ACCAD comparison from the local quick-walk ZIP."""

from pathlib import Path

import numpy as np

from preview_walk import FPS, joint_positions, load_clip
from walkedit.timing import source_times
from walkedit.viewer import write_tracks


def main():
    clip, clock = load_clip(Path("data/accad-quickwalk.zip"))
    times = np.arange(120) / FPS
    original, parents = joint_positions(clip, clock, 2 + times)
    mapping = source_times(120, FPS, FPS, 1.5)
    edited, _ = joint_positions(clip, clock, 2 + mapping)
    origin = original[0, 0].copy()
    origin[1] = 0
    write_tracks(
        Path("web/walk-demo.json"),
        (original - origin) / 100,
        (edited - origin) / 100,
        parents,
        FPS,
        toes=[clip.get_joints_names().index(name) for name in ("ltoes", "rtoes")],
        source_times=mapping,
        head=clip.get_joints_names().index("head"),
    )


if __name__ == "__main__":
    main()
