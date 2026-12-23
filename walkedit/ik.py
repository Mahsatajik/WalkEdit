"""Analytic two-link leg IK in world coordinates."""

import numpy as np


def solve_leg(hip, knee, ankle, target, previous_bend=None):
    """Project the ankle onto the reachable shell, then intersect two spheres."""
    thigh = np.linalg.norm(knee - hip)
    shin = np.linalg.norm(ankle - knee)
    distance = np.linalg.norm(target - hip)
    if min(thigh, shin, distance) < 1e-8:
        return knee, ankle, previous_bend
    axis = (target - hip) / distance
    reach = np.clip(distance, abs(thigh - shin) + 1e-9, thigh + shin)
    along = (thigh**2 - shin**2 + reach**2) / (2 * reach)
    radius = np.sqrt(max(0.0, thigh**2 - along**2))

    # Transport the input bend plane to the new hip-to-ankle direction.
    normal = np.cross(ankle - hip, knee - hip)
    bend = np.cross(normal, axis)
    if np.linalg.norm(bend) < 1e-7:
        pole = previous_bend
        if pole is None or abs(pole @ axis) > 0.999:
            pole = np.eye(3)[np.argmin(np.abs(axis))]
        bend = pole - (pole @ axis) * axis
    bend /= np.linalg.norm(bend)
    return hip + along * axis + radius * bend, hip + reach * axis, bend


def correct_leg(frames, parents, toe, offsets):
    """Move the knee, ankle and toe while keeping the foot orientation fixed."""
    ankle = parents[toe]
    knee = parents[ankle]
    hip = parents[knee]
    if min(ankle, knee, hip) < 0:
        raise ValueError("Expected a hip, knee and ankle above each toe.")
    result = frames[:, [knee, ankle, toe]].copy()
    bend = None
    for i, (dx, dz) in enumerate(offsets):
        frame = frames[i]
        if abs(dx) + abs(dz) < 1e-9:
            continue
        target = frame[ankle] + [dx, 0, dz]
        new_knee, new_ankle, bend = solve_leg(
            frame[hip], frame[knee], frame[ankle], target, bend
        )
        result[i] = new_knee, new_ankle, new_ankle + (frame[toe] - frame[ankle])
    return [knee, ankle, toe], result
