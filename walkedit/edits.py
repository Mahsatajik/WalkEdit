"""Shared timing edit contract for command parsers and render workers."""

from dataclasses import asdict, dataclass


class CommandError(ValueError):
    """A command needs clarification before any motion is changed."""


@dataclass(frozen=True)
class EditPlan:
    speed: float = 1.0
    start: float | None = None
    end: float | None = None
    transition: float = 0.0

    def validate(self, duration):
        from .timing import validate_interval

        if (self.start is None) != (self.end is None):
            raise CommandError("Specify both interval boundaries.")
        if not 0.25 <= self.speed <= 4:
            raise CommandError("Choose a speed between 0.25x and 4x.")
        try:
            validate_interval(duration, self.start, self.end, self.transition)
        except ValueError as error:
            raise CommandError(str(error)) from error
        return self

    def to_dict(self):
        return asdict(self)

    def describe(self):
        scope = (
            "the whole motion"
            if self.start is None
            else f"source seconds {self.start:g}-{self.end:g}"
        )
        ramp = (
            f", with {self.transition:g}s smooth transitions" if self.transition else ""
        )
        return f"{self.speed:g}x speed over {scope}{ramp}"


@dataclass(frozen=True)
class Command:
    action: str
    plan: EditPlan | None = None
