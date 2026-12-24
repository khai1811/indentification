"""Split raw data (images + YOLO labels) into train/val/test and generate data.yaml."""

import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from preprocessing.constants import IMAGE_EXTENSIONS, SPLIT_NAMES


@dataclass(frozen=True)
class SplitConfig:
    """Dataset split configuration."""

    raw_dir: Path
    out_dir: Path
    classes: list[str] | None = None
    val_ratio: float = 0.2
    test_ratio: float = 0.0
    seed: int = 42
    overwrite: bool = False

    def __post_init__(self) -> None:
        if not (0 < self.val_ratio < 1 and 0 <= self.test_ratio < 1 and self.val_ratio + self.test_ratio < 1):
            raise ValueError("Cần 0 < val < 1, 0 <= test < 1 và val + test < 1")

        if self.out_dir.resolve() == self.raw_dir.resolve():
            raise ValueError("Thư mục đầu ra phải khác thư mục dữ liệu thô")


def prepare_dataset(config: SplitConfig) -> Path:
    """Create a YOLO dataset in out_dir and return the path to data.yaml."""
    labels_dir = config.raw_dir / "labels"
    names = config.classes or load_class_names(config.raw_dir / "classes.txt")

    images = find_images(config.raw_dir / "images")
    check_labels(images, labels_dir, len(names))

    splits = split_images(images, config)

    clear_output(config.out_dir, overwrite=config.overwrite)

    for split, image_paths in splits.items():
        copy_split(image_paths, labels_dir, config.out_dir, split)
        print(f"{split}: {len(image_paths)} ảnh")

    return write_data_yaml(config.out_dir, list(splits), names)


def link_dataset(source: Path, out_dir: Path, *, overwrite: bool) -> Path:
    """Write a data.yaml in out_dir that points to an already split dataset."""
    target = out_dir / "data.yaml"

    if target.resolve() == source.resolve():
        raise ValueError("Thư mục đầu ra phải khác thư mục chứa data.yaml gốc")

    content = yaml.safe_load(source.read_text(encoding="utf-8"))

    if not isinstance(content, dict):
        raise ValueError(f"{source} không phải file data.yaml hợp lệ")

    # The original root often comes from another machine, so reset it.
    content["path"] = str(source.parent.resolve())

    clear_output(out_dir, overwrite=overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return target


def load_class_names(path: Path) -> list[str]:
    """Read class names from a file, one per line."""
    if not path.is_file():
        raise FileNotFoundError(f"Chưa có tên class: truyền --classes hoặc tạo {path} (mỗi dòng một class)")

    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if not names:
        raise ValueError(f"{path} đang trống")

    return names


def find_images(images_dir: Path) -> list[Path]:
    """List images, rejecting duplicate stems because they would share a label file."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục {images_dir}")

    images = sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    seen = set()

    for image in images:
        if image.stem in seen:
            raise ValueError(f"Có nhiều ảnh cùng tên '{image.stem}' trong {images_dir}")

        seen.add(image.stem)

    return images


def label_path(image: Path, labels_dir: Path) -> Path:
    """Return the label path for an image."""
    return labels_dir / f"{image.stem}.txt"


def check_labels(images: list[Path], labels_dir: Path, num_classes: int) -> None:
    """Validate all label files and warn about images without labels."""
    labels = [label for image in images if (label := label_path(image, labels_dir)).is_file()]

    if images and not labels:
        raise ValueError(f"Không ảnh nào có nhãn trong {labels_dir}")

    for label in labels:
        check_label(label, num_classes)

    if missing := len(images) - len(labels):
        print(f"Cảnh báo: {missing} ảnh không có nhãn, được coi là ảnh nền")


def check_label(path: Path, num_classes: int) -> None:
    """Raise ValueError if a label file contains an invalid class id."""
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue

        class_id = line.split()[0]

        if not class_id.isdecimal() or int(class_id) >= num_classes:
            raise ValueError(f"{path}:{number}: class id '{class_id}' không nằm trong 0..{num_classes - 1}")


def split_images(images: list[Path], config: SplitConfig) -> dict[str, list[Path]]:
    """Shuffle and split images by ratio; omit the test split if its ratio is 0."""
    val_count = max(1, round(len(images) * config.val_ratio))
    test_count = max(1, round(len(images) * config.test_ratio)) if config.test_ratio else 0

    if len(images) <= val_count + test_count:
        raise ValueError(f"Chỉ có {len(images)} ảnh, không đủ để chia")

    shuffled = random.Random(config.seed).sample(images, k=len(images))

    splits = {
        "train": shuffled[val_count + test_count :],
        "val": shuffled[:val_count],
        "test": shuffled[val_count : val_count + test_count],
    }

    return {name: splits[name] for name in SPLIT_NAMES if splits[name]}


def clear_output(out_dir: Path, *, overwrite: bool) -> None:
    """Remove the existing dataset if overwrite is set, otherwise raise an error."""
    existing = [path for name in ("images", "labels") if (path := out_dir / name).exists()]

    if existing and not overwrite:
        raise FileExistsError(f"{out_dir} đã có dữ liệu, thêm --overwrite để tạo lại")

    for path in existing:
        shutil.rmtree(path)


def copy_split(images: list[Path], labels_dir: Path, out_dir: Path, split: str) -> None:
    """Copy the images and labels of one split into out_dir."""
    images_out = out_dir / "images" / split
    labels_out = out_dir / "labels" / split

    images_out.mkdir(parents=True)
    labels_out.mkdir(parents=True)

    for image in images:
        shutil.copy2(image, images_out)

        label = label_path(image, labels_dir)

        if label.is_file():
            shutil.copy2(label, labels_out)


def write_data_yaml(out_dir: Path, splits: list[str], names: list[str]) -> Path:
    """Write data.yaml without a "path" key, so Ultralytics uses its parent as the root."""
    content = {split: f"images/{split}" for split in splits} | {"names": dict(enumerate(names))}

    path = out_dir / "data.yaml"
    path.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return path
