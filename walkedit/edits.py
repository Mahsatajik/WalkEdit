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

    region: str | None = None
    mix: int = 100
    reach: str = "free"
    smooth: bool = False
    plant: bool = False
    keyframes: dict | None = None

    def validate(self, duration):
        from .keyframes import validate_keys
        from .refinement import REGIONS
        from .timing import validate_interval

        if self.keyframes is not None:
            validate_keys(self.keyframes, duration, self.plant)
        if self.region is not None and self.region not in REGIONS:
            raise CommandError("Choose a supported body region.")
        if type(self.mix) is not int or not 1 <= self.mix <= 100:
            raise CommandError("Use an edit mix from 1 to 100 percent.")
        if type(self.smooth) is not bool or type(self.plant) is not bool:
            raise CommandError("Invalid refinement options.")
        if self.region is None and (
            self.reach != "free" or self.mix != 100 or self.smooth or self.plant
        ):
            raise CommandError("Choose a region before refining.")
        if self.reach not in ("free", "overhead", "forward") or (
            self.region == "legs" and self.reach != "free"
        ):
            raise CommandError("Choose an arm region to control the hands.")
        if self.plant and self.region not in ("legs", "full"):
            raise CommandError("Foot stabilization requires full body or legs.")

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
        if self.keyframes is None:
            del data["keyframes"]
        if self.region is None:
            for field in ("region", "mix", "reach", "smooth", "plant"):
                del data[field]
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
        if self.region:
            description += f" · {self.region} at {self.mix}%"
            if self.reach != "free":
                description += f" · hands {self.reach}"
            if self.smooth:
                description += " · smoothed"
            if self.plant:
                description += " · preserve steps"
        if self.keyframes:
            description += f" · {len(self.keyframes['keys'])} joint keys"
        return description


@dataclass(frozen=True)
class Command:
    action: str
    plan: EditPlan | None = None
