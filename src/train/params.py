"""Read training parameters from the installed Ultralytics default.yaml.

This keeps the CLI in sync with the library without listing parameters by hand.
"""

import re
from dataclasses import dataclass
from typing import Any

import yaml
from ultralytics.utils import DEFAULT_CFG_PATH

from train.constants import PARAM_PATTERN, SECTION_PATTERN, SKIP_KEYS, SKIP_SECTIONS


@dataclass(frozen=True)
class Param:
    """A single Ultralytics training parameter."""

    name: str
    types: tuple[str, ...]  # e.g. ("int", "list")
    default: Any
    help: str
    section: str


def load_params() -> list[Param]:
    """Return every parameter that affects training, in default.yaml order."""
    text = DEFAULT_CFG_PATH.read_text(encoding="utf-8")
    defaults = yaml.safe_load(text)

    params, section = [], ""

    for line in text.splitlines():
        if match := SECTION_PATTERN.match(line):
            section = match[1]
        elif match := PARAM_PATTERN.match(line):
            name, annotation, description = match.groups()

            if section in SKIP_SECTIONS or name in SKIP_KEYS:
                continue

            types = re.sub(r"\[.*?\]|, optional", "", annotation).split("|")

            params.append(Param(name, tuple(t.strip() for t in types), defaults[name], description, section))

    return params


def parse_value(text: str, types: tuple[str, ...]) -> Any:
    """Convert a CLI string to one of the allowed types, or raise ValueError."""
    lowered = text.strip().lower()

    if lowered in {"none", "null"}:
        return None

    if "bool" in types and lowered in {"true", "false"}:
        return lowered == "true"

    for name, convert in (("int", int), ("float", float)):
        if name in types:
            try:
                return convert(text)
            except ValueError:
                pass

    if "list" in types and re.fullmatch(r"\[?\s*\d+(\s*,\s*\d+)*\s*,?\s*\]?", text):
        return [int(number) for number in re.findall(r"\d+", text)]

    if "str" in types:
        return text

    raise ValueError(f"cần kiểu {' | '.join(types)}, nhận được '{text}'")
