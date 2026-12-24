"""CLI options for the train command, generated from the Ultralytics config."""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from train.config import TrainConfig
from train.constants import PROJECT_DEFAULTS
from train.params import Param, load_params, parse_value
from train.trainer import resume_training, start_training


def _converter(param: Param) -> Callable[[str], Any]:
    def convert(text: str) -> Any:
        try:
            return parse_value(text, param.types)
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from None

    return convert


def add_arguments(p: argparse.ArgumentParser) -> None:
    groups = {}

    for param in load_params():
        if param.section not in groups:
            groups[param.section] = p.add_argument_group(param.section)

        flags = [f"--{param.name}"]

        if "_" in param.name:
            flags.append(f"--{param.name.replace('_', '-')}")

        default = PROJECT_DEFAULTS.get(param.name, param.default)
        options = {}

        if "bool" in param.types:
            # Accept both "--cos_lr" and "--cos_lr False".
            options = {"nargs": "?", "const": True}

        groups[param.section].add_argument(
            *flags,
            dest=param.name,
            type=_converter(param),
            metavar="|".join(param.types).upper(),
            # Keep only options the user typed, so --cfg and checkpoint values survive.
            default=argparse.SUPPRESS,
            help=f"{param.help} (mặc định: {default})".replace("%", "%%"),
            **options,
        )


def run(args: argparse.Namespace) -> None:
    overrides = {key: value for key, value in vars(args).items() if key not in {"command", "run", "resume"}}

    if getattr(args, "resume", False):
        if not overrides.get("model"):
            raise ValueError("--resume cần --model trỏ tới file last.pt của lần train trước")

        checkpoint = Path(overrides["model"])
        options = {key: value for key, value in overrides.items() if key != "model"}

        best = resume_training(checkpoint, options)
    else:
        best = start_training(TrainConfig.from_overrides(overrides))

    print(f"Trọng số tốt nhất: {best}")
