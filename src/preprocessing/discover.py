"""Locate a YOLO dataset inside a directory."""

import os
from dataclasses import dataclass
from pathlib import Path

from preprocessing.constants import DATA_YAML_NAMES, IMAGE_EXTENSIONS


@dataclass(frozen=True)
class DatasetSource:
    """Either an existing data.yaml, or a directory holding images/ and labels/."""

    data_yaml: Path | None = None
    raw_dir: Path | None = None


def find_dataset(root: Path) -> DatasetSource:
    """Find the only dataset under root, preferring one that has a data.yaml."""
    if not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục {root}")

    yaml_files, raw_dirs = [], []

    for current, directories, files in os.walk(root):
        folder = Path(current)
        yaml_files += [folder / name for name in files if name in DATA_YAML_NAMES]

        if {"images", "labels"} <= set(directories) and has_images(folder / "images"):
            raw_dirs.append(folder)

    candidates = yaml_files or raw_dirs

    if not candidates:
        raise FileNotFoundError(f"Không có dataset YOLO trong {root}: cần data.yaml, hoặc images/ có ảnh và labels/")

    if len(candidates) > 1:
        found = "\n  ".join(str(path) for path in sorted(candidates))
        raise ValueError(f"Có nhiều dataset trong {root}, hãy chỉ rõ một thư mục:\n  {found}")

    if yaml_files:
        return DatasetSource(data_yaml=yaml_files[0])

    return DatasetSource(raw_dir=raw_dirs[0])


def has_images(folder: Path) -> bool:
    """Check whether the directory directly contains at least one image."""
    with os.scandir(folder) as entries:
        return any(Path(entry.name).suffix.lower() in IMAGE_EXTENSIONS for entry in entries)
