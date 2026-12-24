"""YOLO model training."""

from pathlib import Path
from typing import Any

from ultralytics import YOLO

from paths import DATA_YAML
from train.config import TrainConfig
from train.constants import RESUME_KEYS


def start_training(config: TrainConfig) -> Path:
    """Start a new training run and return the path to the best weights."""
    if Path(config.data) == DATA_YAML and not DATA_YAML.is_file():
        raise FileNotFoundError(f"Không tìm thấy {DATA_YAML}, hãy chạy lệnh preprocess hoặc truyền --data")

    model = YOLO(config.model, task=config.task)
    model.train(data=config.data, **config.options)

    return find_best_weights(model)


def resume_training(checkpoint: Path, overrides: dict[str, Any]) -> Path:
    """Resume an interrupted run and return the path to the best weights."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint {checkpoint}")

    model = YOLO(checkpoint)
    check_resumable(model, checkpoint)

    allowed_keys = RESUME_KEYS
    old_data = model.ckpt["train_args"]["data"]

    if not Path(old_data).exists():
        # Without a replacement dataset, Ultralytics silently falls back to coco8.
        new_data = overrides.get("data")

        if new_data is None or not Path(new_data).exists():
            raise FileNotFoundError(f"Dataset của lần train trước không còn ({old_data}), hãy truyền --data")

        allowed_keys = RESUME_KEYS | {"data"}

    ignored_keys = sorted(overrides.keys() - allowed_keys)

    if ignored_keys:
        print(f"Cảnh báo: --resume dùng lại cấu hình cũ, bỏ qua: {', '.join(ignored_keys)}")

    options = {key: value for key, value in overrides.items() if key in allowed_keys}

    model.train(resume=True, **options)

    return find_best_weights(model)


def check_resumable(model: YOLO, checkpoint: Path) -> None:
    """Raise ValueError if the checkpoint cannot be resumed.

    Finished checkpoints have no optimizer state, in which case Ultralytics silently
    starts a new run with its default dataset and output directory.
    """
    state = model.ckpt or {}

    if state.get("epoch", -1) < 0 or state.get("optimizer") is None:
        raise ValueError(f"{checkpoint} đã train xong hoặc không phải checkpoint dở dang, không thể --resume")


def find_best_weights(model: YOLO) -> Path:
    """Return best.pt from the latest run, or last.pt if it does not exist."""
    best = Path(model.trainer.best)

    return best if best.exists() else Path(model.trainer.last)
