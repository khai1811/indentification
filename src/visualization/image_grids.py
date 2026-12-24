"""Grids of labeled and predicted images."""

import math
import random
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

from dataset import Dataset, read_boxes
from preprocessing.constants import IMAGE_EXTENSIONS
from visualization.constants import GRID_COLUMNS, PRIMARY_COLOR, TEXT_COLOR
from visualization.style import save_figure


def plot_labeled_samples(dataset: Dataset, path: Path, limit: int, seed: int = 0) -> Path:
    """Draw random training images with their labeled boxes."""
    images = dataset.splits.get("train", [])

    if not images:
        raise ValueError("Tập train không có ảnh nào")

    samples = random.Random(seed).sample(images, k=min(limit, len(images)))
    figure, panels = create_grid(len(samples), title="Ảnh train và nhãn")

    for axes, image in zip(panels, samples, strict=False):
        width, height = show_image(axes, image)

        for box in read_boxes(image):
            left, top = box.left * width, box.top * height
            box_size = ((box.right - box.left) * width, (box.bottom - box.top) * height)
            axes.add_patch(Rectangle((left, top), *box_size, fill=False, edgecolor=PRIMARY_COLOR, linewidth=1.5))

            axes.text(
                left,
                top,
                dataset.names.get(box.class_id, str(box.class_id)),
                fontsize=7,
                color="white",
                verticalalignment="bottom",
                clip_on=True,
                bbox={"facecolor": PRIMARY_COLOR, "edgecolor": "none", "pad": 1},
            )

    return save_figure(figure, path)


def plot_predictions(predictions_dir: Path, path: Path, limit: int) -> Path:
    """Draw the annotated images saved by the infer command."""
    if not predictions_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy {predictions_dir}, hãy kiểm tra lại --predictions")

    images = sorted(file for file in predictions_dir.iterdir() if file.suffix.lower() in IMAGE_EXTENSIONS)[:limit]

    if not images:
        raise ValueError(f"Không có ảnh kết quả trong {predictions_dir}")

    figure, panels = create_grid(len(images), title="Kết quả nhận diện")

    for axes, image in zip(panels, images, strict=False):
        show_image(axes, image)

    return save_figure(figure, path)


def create_grid(count: int, title: str) -> tuple[Figure, list[Axes]]:
    """Create enough image panels for count images."""
    columns = min(count, GRID_COLUMNS)
    rows = math.ceil(count / columns)

    figure = Figure(figsize=(3.4 * columns, 3.4 * rows + 0.4), layout="constrained")
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT_COLOR)
    panels = list(figure.subplots(rows, columns, squeeze=False).flat)

    for axes in panels:
        axes.set_axis_off()

    return figure, panels


def show_image(axes: Axes, path: Path) -> tuple[int, int]:
    """Show an image and return its width and height."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    axes.imshow(image)

    return image.size
