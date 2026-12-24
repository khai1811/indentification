"""Read YOLO datasets described by a data.yaml file."""

from dataclasses import dataclass
from pathlib import Path

from ultralytics.data.utils import check_det_dataset, img2label_paths

from preprocessing.constants import IMAGE_EXTENSIONS


@dataclass(frozen=True)
class Box:
    """A labeled box with normalized corner coordinates."""

    class_id: int
    left: float
    top: float
    right: float
    bottom: float


@dataclass(frozen=True)
class Dataset:
    """Class names and image paths of each split."""

    names: dict[int, str]
    splits: dict[str, list[Path]]


def load_dataset(data_yaml: Path) -> Dataset:
    """Resolve the images of every split in data.yaml."""
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Không tìm thấy {data_yaml}")

    config = check_det_dataset(str(data_yaml), autodownload=False)
    splits = {name: list_images(config[name]) for name in ("train", "val", "test") if config.get(name)}

    return Dataset(names=config["names"], splits=splits)


def list_images(sources: str | list[str]) -> list[Path]:
    """List images from directories or .txt files, as allowed in data.yaml."""
    paths = [Path(source) for source in ([sources] if isinstance(sources, str) else sources)]
    images = []

    for path in paths:
        if path.is_dir():
            images += [file for file in path.rglob("*") if file.suffix.lower() in IMAGE_EXTENSIONS]
        elif path.is_file():
            lines = path.read_text(encoding="utf-8").splitlines()
            images += [path.parent / line.strip() for line in lines if line.strip()]

    return sorted(images)


def read_boxes(image: Path) -> list[Box]:
    """Read the labels of an image; polygons are reduced to their bounding box."""
    label = Path(img2label_paths([str(image)])[0])

    if not label.is_file():
        return []

    boxes = []

    for line in label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        class_id, *values = (float(value) for value in line.split())

        if len(values) == 4:  # noqa: PLR2004
            x, y, width, height = values
            corners = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
        else:
            xs, ys = values[::2], values[1::2]
            corners = (min(xs), min(ys), max(xs), max(ys))

        boxes.append(Box(int(class_id), *corners))

    return boxes
