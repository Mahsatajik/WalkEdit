"""Motion clocks and array resampling, independent of file formats."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def validate_interval(duration, start, end, transition):
    """Resolve missing boundaries and check the ramp in source seconds."""
    start = 0.0 if start is None else start
    end = duration if end is None else end
    if not 0 <= start < end <= duration:
        raise ValueError(f"Expected 0 <= start < end <= {duration:.3f} seconds.")
    if not np.isfinite(transition) or transition < 0 or transition > (end - start) / 2:
        raise ValueError(
            "Transition must be finite, nonnegative, and at most half the edited interval."
        )

    return start, end


def source_times(
    frames, source_fps, output_fps, speed, start=None, end=None, transition=0
):
    """Map the output frame clock to source time, in seconds."""
    if frames < 2 or min(source_fps, output_fps, speed) <= 0:
        raise ValueError("Need at least two frames and positive frame rates and speed.")
    if not np.isfinite([source_fps, output_fps, speed]).all():
        raise ValueError("Frame rates and speed must be finite.")
    duration = (frames - 1) / source_fps
    start, end = validate_interval(duration, start, end, transition)

    if transition:
        # Integrate dt_output = dt_source / speed(source) and invert the clock.
        source = np.linspace(
            0, duration, max(1001, int(duration * max(source_fps, output_fps) * 20) + 1)
        )
        ramp = np.minimum((source - start) / transition, (end - source) / transition)
        ramp = np.clip(ramp, 0, 1)
        blend = ramp * ramp * ramp * (10 + ramp * (-15 + 6 * ramp))
        inverse_speed = 1 / (1 + (speed - 1) * blend)
        deltas = np.diff(source) * (inverse_speed[:-1] + inverse_speed[1:]) / 2
        clock = np.concatenate([[0], np.cumsum(deltas)])
        output = (
            np.arange(int(np.floor(clock[-1] * output_fps + 1e-8)) + 1) / output_fps
        )
        return np.interp(output, clock, source)

    segment_duration = (end - start) / speed
    output_duration = start + segment_duration + duration - end
    output = (
        np.arange(int(np.floor(output_duration * output_fps + 1e-8)) + 1) / output_fps
    )
    before = np.minimum(output, start)
    inside = np.clip(output - start, 0, segment_duration) * speed
    after = np.maximum(output - start - segment_duration, 0)
    return np.minimum(before + inside + after, duration)


def interpolate(values, clock, sample_times):
    columns = values.reshape(len(clock), -1)
    sampled = np.column_stack(
        [np.interp(sample_times, clock, column) for column in columns.T]
    )
    return sampled.reshape(len(sample_times), *values.shape[1:])


def resample_rotations(rotations, clock, times):
    """Interpolate axis-angle joints along the shortest rotation path."""
    joints = rotations.reshape(len(clock), -1, 3)
    sampled = [
        Slerp(clock, Rotation.from_rotvec(rotvecs))(times).as_rotvec()
        for rotvecs in joints.transpose(1, 0, 2)
    ]
    return np.stack(sampled, axis=1).reshape(len(times), *rotations.shape[1:])
