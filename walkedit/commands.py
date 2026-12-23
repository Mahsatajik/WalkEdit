"""Deterministic English commands mapped to validated, source-relative time edits."""

import re
from dataclasses import replace

from .edits import Command, CommandError, EditPlan

NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
INTERVAL = re.compile(
    rf"\bfrom\s+({NUMBER})\s*(?:seconds|sec|s)?\s+to\s+({NUMBER})\s*(?:seconds|sec|s)?"
)
SPEED = re.compile(
    rf"(?<![\w.\-])(?P<factor>{NUMBER})\s*x\b"
    rf"|(?<![\w.\-])(?P<percent>{NUMBER})\s*%\s*(?P<direction>faster|slower)\b"
    r"|\b(?P<phrase>twice as fast|double speed|half speed)\b"
)
TRANSITION = re.compile(
    rf"\b(?:transition|ramp)s?(?:\s+(?:of|to))?\s+({NUMBER})\s*(?:seconds|sec|s)\b"
)
ALLOWED_WORDS = frozenset(
    "please can could would you i want like make it this that the a an to at speed walk walking move motion retime play playback faster slower fast slow as twice double half whole entire full clip for with and smooth smoother smoothly transition transitions ramp ramps of no remove smoothing hard seconds s sec use set change apply".split()  # noqa: SIM905 - Keep the vocabulary compact.
)


def _single_match(pattern, text, error):
    matches = pattern.finditer(text)
    first = next(matches, None)
    if next(matches, None):
        raise CommandError(error)
    return first


def _speed_value(match, current_speed):
    if match["factor"]:
        return float(match["factor"])
    if match["percent"]:
        sign = 1 if match["direction"] == "faster" else -1
        return current_speed * (1 + sign * float(match["percent"]) / 100)
    return 0.5 if match["phrase"] == "half speed" else 2


def check_timing_request(text):
    """Reject known unsupported or compound English commands before inference."""
    if re.search(
        r"\b(jump|run|backward|reverse|turn|rotate|left|right|translate|stop|delete|upload|camera)\b",
        text,
    ):
        raise CommandError(
            "I can edit timing, not poses or direction. Try: Set speed to 1.5x."
        )
    if re.search(r"\b(then|afterwards|instead of)\b", text):
        raise CommandError("Send one timing edit at a time.")
    if re.search(r"\b(?:do not|don't|never|avoid)\b", text):
        raise CommandError(
            "Tell me the speed you want to apply, rather than a speed to avoid."
        )


def parse_command(message, current, duration):
    """Absolute x-speeds use the original motion; percentages modify the current speed."""
    text = message.strip().lower().replace("\u00d7", "x").replace("\u2013", "-")
    if not text or len(text) > 500:
        raise CommandError("Enter an English motion command, up to 500 characters.")
    if re.fullmatch(r"(?:please )?undo(?: (?:that|last edit))?[.!]?", text):
        return Command("undo")
    if re.fullmatch(
        r"(?:please )?(?:reset(?: (?:the )?(?:motion|speed))?|normal speed|original speed|restore original)(?: please)?[.!]?",
        text,
    ):
        return Command("edit", EditPlan())
    if text == "clear refinement":
        return Command(
            "edit",
            replace(
                current, region=None, mix=100, reach="free", smooth=False, plant=False
            ),
        )
    raise_arms = re.fullmatch(
        r"raise (?:the )?(both|left|right) arms? (?:overhead|above (?:the )?head)[.!]?",
        text,
    )
    if raise_arms:
        region = "arms" if raise_arms[1] == "both" else raise_arms[1]
        return Command(
            "edit",
            replace(
                current, region=region, reach="overhead", mix=100, plant=False
            ).validate(duration),
        )
    refinement = re.fullmatch(
        r"refine ([a-z]+) (\d{1,3})% (free|overhead|forward)( smooth)?( plant)?", text
    )
    if refinement:
        region, mix, reach, smooth, plant = refinement.groups()
        return Command(
            "edit",
            replace(
                current,
                region=region,
                mix=int(mix),
                reach=reach,
                smooth=bool(smooth),
                plant=bool(plant),
            ).validate(duration),
        )
    if text.startswith("motionfix:"):
        prompt = message.partition(":")[2].strip()
        return Command(
            "edit",
            replace(
                current, style=None, strength=100, motionfix=prompt, seed=0
            ).validate(duration),
        )
    check_timing_request(text)
    if text in ("new variation", "another variation"):
        if not (current.style or current.motionfix):
            raise CommandError("Choose a walking style first.")
        return Command(
            "edit", replace(current, seed=current.seed + 1).validate(duration)
        )
    if text in ("clear style", "original style"):
        return Command(
            "edit", replace(current, style=None, motionfix=None, strength=100, seed=0)
        )
    style = re.fullmatch(
        r"(?:walk |style |make (?:it|him|her|the walk|the person) (?:look |walk )?)?"
        r"(?:more )?(tired|confident|energetic)(?:ly|ally)?(?: (?:at )?(\d{1,3})%)?(?: seed (\d{1,10}))?[.!]?",
        text,
    )
    if style:
        plan = replace(
            current,
            style=style[1],
            motionfix=None,
            strength=int(style[2] or 100),
            seed=int(style[3] or 0),
        )
        return Command("edit", plan.validate(duration))
    updates = {}
    interval = _single_match(INTERVAL, text, "Use one source interval per edit.")
    if interval:
        updates.update(start=float(interval[1]), end=float(interval[2]))
    elif re.search(r"\b(from|between|interval|segment|only)\b", text):
        raise CommandError("Specify the interval as: from 0.5 to 1.5 seconds.")
    if re.search(r"\b(whole|entire|full)\b", text):
        if interval:
            raise CommandError("Choose either the whole motion or a source interval.")
        updates.update(start=None, end=None, transition=0)
    speed = _single_match(
        SPEED, text, "Specify a single speed. For example: Set speed to 1.5x."
    )
    if speed:
        updates["speed"] = _speed_value(speed, current.speed)

    transition = _single_match(
        TRANSITION, text, "Specify a single transition duration."
    )
    if transition:
        updates["transition"] = float(transition[1])
    elif re.search(r"\b(?:no smoothing|remove smoothing|hard transition)\b", text):
        updates["transition"] = 0
    elif re.search(r"\b(smooth|smoother|smoothly)\b", text):
        start = updates.get("start", current.start)
        end = updates.get("end", current.end)
        span = (duration if end is None else end) - (0 if start is None else start)
        updates["transition"] = min(0.25, span / 4)

    # Ignore only the exact spans consumed by the parser.
    matches = [match for match in (interval, speed, transition) if match]
    remainder = []
    cursor = 0
    for match in sorted(matches, key=lambda item: item.start()):
        if match.start() < cursor:
            raise CommandError("Specify the speed and source interval separately.")
        remainder.append(text[cursor : match.start()])
        cursor = match.end()
    remainder.append(text[cursor:])
    remainder = " ".join(remainder)
    if re.search(r"\d|[-+]\s*(?:\d|\.)", remainder) or not updates:
        raise CommandError(
            "Use an explicit speed, such as: Set speed to 1.5x. You can also say: Make it 20% slower."
        )
    if set(re.findall(r"[a-z]+", remainder)) - ALLOWED_WORDS:
        raise CommandError(
            "I support timing commands such as: Set speed to 1.5x from 0.5 to 1.5 seconds. Send other edits separately."
        )
    return Command("edit", replace(current, **updates).validate(duration))
