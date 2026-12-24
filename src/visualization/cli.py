"""CLI options for the visualize command."""

import argparse
from pathlib import Path

from dataset import load_dataset
from paths import CHARTS_DIR
from visualization.dataset_charts import plot_class_counts
from visualization.image_grids import plot_labeled_samples, plot_predictions
from visualization.training_charts import plot_training


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", type=Path, help="data.yaml: vẽ số đối tượng theo class và ảnh mẫu có nhãn")
    p.add_argument("--run", type=Path, dest="run_dir", help="thư mục lần train: vẽ loss và metric theo epoch")
    p.add_argument("--predictions", type=Path, help="thư mục kết quả infer: ghép ảnh đã nhận diện")
    p.add_argument("--out", type=Path, default=CHARTS_DIR, help="thư mục lưu biểu đồ")
    p.add_argument("--limit", type=int, default=8, help="số ảnh tối đa trong mỗi lưới ảnh")


def run(args: argparse.Namespace) -> None:
    if not (args.data or args.run_dir or args.predictions):
        raise ValueError("Cần ít nhất một trong --data, --run, --predictions")

    if args.limit < 1:
        raise ValueError("--limit phải lớn hơn 0")

    charts = []

    if args.data:
        dataset = load_dataset(args.data)
        charts.append(plot_class_counts(dataset, args.out / "classes.png"))
        charts.append(plot_labeled_samples(dataset, args.out / "samples.png", args.limit))

    if args.run_dir:
        charts.append(plot_training(args.run_dir, args.out / "training.png"))

    if args.predictions:
        charts.append(plot_predictions(args.predictions, args.out / "predictions.png", args.limit))

    for chart in charts:
        print(f"Đã lưu biểu đồ: {chart}")
