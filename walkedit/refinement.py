"""Skeleton-space constraints for the ACCAD demo, in metres and Y-up."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial.transform import Rotation

from .contacts import stabilize
from .generation import UP, basis, unit
from .timing import interpolate

REGIONS = {
    "full": range(22),
    "upper": range(2, 14),
    "left": (8, 9),
    "right": (12, 13),
    "arms": (8, 9, 12, 13),
    "legs": range(14, 22),
}


def swing(source, goal, amount):
    """Rotate a bone through a fraction of its arc, retaining its length."""
    axis = np.cross(source, goal)
    length = np.linalg.norm(axis, axis=1)
    dot = (source * goal).sum(axis=1)
    # Opposite directions have infinitely many arcs. Pick a perpendicular.
    opposite = (length < 1e-9) & (dot < 0)
    if opposite.any():
        bones = source[opposite]
        axis[opposite] = np.cross(bones, np.eye(3)[np.argmin(abs(bones), axis=1)])
    angle = np.arctan2(length, dot) * amount
    return Rotation.from_rotvec(unit(axis) * angle[:, None]).apply(source)


def constrain(source, generated, parents, plan):
    selected = REGIONS[plan["region"]]
    amount = plan["mix"] / 100
    delta = generated - source
    if plan["smooth"]:
        # Smooth only the edit residual, leaving the measured gait intact.
        delta = gaussian_filter1d(delta, 1.25, axis=0, mode="nearest")
    candidate = source + delta
    out = source.copy()
    if 0 in selected and not plan["plant"]:
        out[:, 0] += amount * delta[:, 0]
    forward, right = basis(source)
    for i, parent in enumerate(parents[1:], 1):
        if i not in selected or (plan["plant"] and i in (14, 18)):
            continue
        bone = source[:, i] - source[:, parent]
        goal = candidate[:, i] - candidate[:, parent]
        if plan["reach"] != "free" and i in (8, 9, 12, 13):
            # Two-link reach with a small elbow bend and outward clearance.
            side = right if i >= 12 else -right
            upper = i in (8, 12)
            if plan["reach"] == "overhead":
                goal = UP + (0.32 if upper else -0.15) * side + 0.1 * forward
            else:
                goal = forward + (-0.22 if upper else 0.22) * UP
        out[:, i] = out[:, parent] + swing(bone, goal, amount)
    return out


def plant_feet(original, edited, fps, toes, times, parents):
    """Bake independent leg IK only when it reduces source-stance toe drift."""
    report = stabilize(original, edited, fps, toes, times, parents=parents)
    stats = {
        "samples": report["samples"],
        "before": report["before"],
        "after": report["before"],
    }
    if not report["samples"]:
        return stats
    # Match the measured leg at contact. Ease out over 100 ms of swing
    # so the generated pose can resume without snapping at toe-off.
    reference = interpolate(original, np.arange(len(original)) / fps, times)
    anchored = edited.copy()
    for toe, stance in zip(toes, np.asarray(report["stance"]).T):
        if not stance.any():
            continue
        taper = np.clip(1 - distance_transform_edt(~stance) / (0.1 * fps), 0, 1)
        weight = taper**2 * (3 - 2 * taper)
        ankle = parents[toe]
        for joint in (parents[ankle], ankle, toe):
            parent = parents[joint]
            bone = edited[:, joint] - edited[:, parent]
            goal = reference[:, joint] - reference[:, parent]
            anchored[:, joint] = anchored[:, parent] + swing(bone, goal, weight)
    # Retain the best measured solution. Some ankle targets are unreachable.
    locked = stabilize(original, anchored, fps, toes, times, parents=parents)
    if locked["before"] < stats["after"]:
        edited[:] = anchored
        stats["after"] = locked["before"]
    for candidate in (report, locked):
        if candidate["ik"]["after"] < stats["after"]:
            for leg in candidate["ik"]["legs"]:
                edited[:, leg["ids"]] = leg["positions"]
            stats["after"] = candidate["ik"]["after"]
    return stats
