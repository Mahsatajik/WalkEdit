"""Source-time endpoint offsets for the ACCAD skeleton."""

import numpy as np

from .edits import CommandError
from .ik import solve_leg

# Endpoint -> proximal joint, hinge, optional rigid toe.
CHAINS = {9: (7, 8, None), 13: (11, 12, None), 16: (14, 15, 17), 20: (18, 19, 21)}


def validate_keys(layer, duration, plant=False):
    if not isinstance(layer, dict) or set(layer) != {"start", "end", "keys"}:
        raise CommandError("Expected a keyframe interval and keys.")
    start, end, keys = layer["start"], layer["end"], layer["keys"]
    last = round(duration * 1000)
    if type(start) != int or type(end) != int or not 0 <= start < end <= last:
        raise CommandError("Select an interval within the source clip.")
    if not isinstance(keys, list) or not 1 <= len(keys) <= 128:
        raise CommandError("Supply 1 to 128 keyframes.")
    seen = set()
    for row in keys:
        if (
            not isinstance(row, list)
            or len(row) != 5
            or any(type(v) != int for v in row)
        ):
            raise CommandError(
                "Each key needs a joint, milliseconds and three integer centimetres."
            )
        joint, time, *offset = row
        if joint not in CHAINS or max(map(abs, offset)) > 100 or (joint, time) in seen:
            raise CommandError("Invalid joint, offset or duplicate key.")
        if not start <= time <= end or (time == start != 0) or (time == end != last):
            raise CommandError(
                "Keep keys inside the interval. Interior boundaries return to the base pose."
            )
        if plant and CHAINS[joint][2] is not None:
            raise CommandError("Clear ankle keys or disable step preservation first.")
        seen.add((joint, time))


def apply_keys(base, times, layer):
    """Ease between targets and clamp unreachable positions to the limb's reach."""
    out = base.copy()
    ms = np.floor(np.asarray(times) * 1000 + 0.5).astype(int)
    for joint, (root, hinge, toe) in CHAINS.items():
        anchors = {layer["start"]: [0] * 3, layer["end"]: [0] * 3}
        keys = {t: xyz for j, t, *xyz in layer["keys"] if j == joint}
        if not keys:
            continue
        anchors.update(keys)
        clock = sorted(anchors)
        weights = np.array([anchors[t] for t in clock]) / 100
        for i in np.flatnonzero((ms >= clock[0]) & (ms <= clock[-1])):
            k = max(1, np.searchsorted(clock, ms[i]))
            u = (ms[i] - clock[k - 1]) / (clock[k] - clock[k - 1])
            delta = weights[k - 1] + u * u * (3 - 2 * u) * (weights[k] - weights[k - 1])
            if np.linalg.norm(delta) < 1e-9:
                continue
            pose = base[i]
            out[i, hinge], out[i, joint], _ = solve_leg(
                pose[root], pose[hinge], pose[joint], pose[joint] + delta
            )
            if toe is not None:
                out[i, toe] = pose[toe] + (out[i, joint] - pose[joint])
    return out
