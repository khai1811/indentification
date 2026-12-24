"""Inference with a trained YOLO model."""

import tempfile
from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO

from dataset import load_dataset
from paths import INFER_DIR


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration for an inference run."""

    weights: Path
    source: str
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 640
    device: str | None = None
    name: str = "exp"
    exist_ok: bool = False
    limit: int | None = None
    save_txt: bool = False
    show: bool = False


def run_inference(config: InferenceConfig) -> Path:
    """Run inference on the source and return the output directory."""
    if not config.weights.is_file():
        raise FileNotFoundError(f"Không tìm thấy trọng số {config.weights}")

    if Path(config.source).suffix not in {".yaml", ".yml"}:
        return predict(config, config.source)

    # Ultralytics streams images listed in a .txt file, but loads a Python list into RAM at once.
    with tempfile.TemporaryDirectory() as temp_dir:
        image_list = Path(temp_dir) / "images.txt"
        write_val_images(Path(config.source), image_list, config.limit)

        return predict(config, str(image_list))


def write_val_images(data_yaml: Path, image_list: Path, limit: int | None) -> None:
    """Write the paths of the validation images to a text file."""
    images = load_dataset(data_yaml).splits.get("val", [])[:limit]

    if not images:
        raise ValueError(f"Tập val của {data_yaml} không có ảnh nào")

    image_list.write_text("\n".join(str(image) for image in images), encoding="utf-8")


def predict(config: InferenceConfig, source: str) -> Path:
    """Run the model, save annotated results and return the output directory."""
    model = YOLO(config.weights)

    results = model.predict(
        source=source,
        conf=config.conf,
        iou=config.iou,
        imgsz=config.imgsz,
        device=config.device,
        project=str(INFER_DIR),
        name=config.name,
        exist_ok=config.exist_ok,
        save=True,
        save_txt=config.save_txt,
        show=config.show,
        stream=True,  # avoid exhausting RAM on long videos
    )

    frame_count = object_count = 0

    for result in results:
        frame_count += 1
        object_count += len(result.boxes) if result.boxes is not None else 0

    print(f"Đã xử lý {frame_count} ảnh/khung hình, phát hiện {object_count} đối tượng")

    return Path(model.predictor.save_dir)
