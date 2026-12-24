"""Configuration for a training run."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from train.constants import IGNORED_FILE_KEYS, PROJECT_DEFAULTS


@dataclass(frozen=True)
class TrainConfig:
    """Model, dataset and remaining options passed to Ultralytics."""

    model: str
    data: str
    task: str | None
    options: dict[str, Any]

    @classmethod
    def from_overrides(cls, overrides: dict[str, Any]) -> "TrainConfig":
        """Merge settings by priority: CLI, cfg file, project defaults."""
        cfg_file = overrides.get("cfg")

        merged = {
            **(load_config_file(Path(cfg_file)) if cfg_file else {}),
            **{key: value for key, value in overrides.items() if key != "cfg"},
        }

        for key, default in PROJECT_DEFAULTS.items():
            if merged.get(key) is None:
                merged[key] = default

        # Ultralytics resolves a relative project against its user-level runs directory.
        merged["project"] = str(Path(merged["project"]).resolve())

        return cls(
            model=merged["model"],
            data=merged["data"],
            task=merged.get("task"),
            options={key: value for key, value in merged.items() if key not in {"model", "data", "task"}},
        )


def load_config_file(path: Path) -> dict[str, Any]:
    """Load training options from a YAML file."""
    content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    if not isinstance(content, dict):
        raise ValueError(f"{path} phải có dạng 'tham_số: giá_trị'")

    return {key: value for key, value in content.items() if key not in IGNORED_FILE_KEYS}
