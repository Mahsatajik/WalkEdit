"""Shared timing edit contract for command parsers and render workers."""

from dataclasses import asdict, dataclass

STYLES = ("tired", "confident", "energetic")


class CommandError(ValueError):
    """A command needs clarification before any motion is changed."""


@dataclass(frozen=True)
class EditPlan:
    speed: float = 1.0
    start: float | None = None
    end: float | None = None
    transition: float = 0.0
    style: str | None = None
    strength: int = 100
    seed: int = 0
    motionfix: str | None = None

    def validate(self, duration):
        from .timing import validate_interval

        if self.motionfix is not None and (
            self.style
            or not isinstance(self.motionfix, str)
            or not 1 <= len(self.motionfix.strip()) <= 240
        ):
            raise CommandError(
                "Use a separate MotionFix instruction of 1–240 characters."
            )
        if self.style is not None and self.style not in STYLES:
            raise CommandError("Choose tired, confident or energetic.")
        if type(self.strength) is not int or not 1 <= self.strength <= 100:
            raise CommandError("Use a style strength from 1 to 100 percent.")
        if type(self.seed) is not int or not 0 <= self.seed <= 2147483647:
            raise CommandError("Invalid variation seed.")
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
        data = asdict(self)
        if self.motionfix is None:
            del data["motionfix"]
        if self.style is None:
            del data["style"], data["strength"]
            if self.motionfix is None:
                del data["seed"]
        return data

    def describe(self):
        scope = (
            "the whole motion"
            if self.start is None
            else f"source seconds {self.start:g}-{self.end:g}"
        )
        ramp = (
            f", with {self.transition:g}s smooth transitions" if self.transition else ""
        )
        description = f"{self.speed:g}x speed over {scope}{ramp}"
        if self.style:
            description += f" · {self.style} upper body at {self.strength}% over the full clip (seed {self.seed})"
        if self.motionfix:
            description += (
                f" · MotionFix full clip (seed {self.seed}): {self.motionfix}"
            )
        return description


@dataclass(frozen=True)
class Command:
    action: str
    plan: EditPlan | None = None
