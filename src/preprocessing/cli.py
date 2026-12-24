"""CLI options for the preprocess command."""

import argparse
from pathlib import Path

from paths import DATASET_DIR, RAW_DIR
from preprocessing.discover import find_dataset
from preprocessing.split import SplitConfig, link_dataset, prepare_dataset


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--raw", type=Path, default=RAW_DIR, help="thư mục dataset, tự tìm data.yaml hoặc images/ và labels/"
    )
    p.add_argument("--out", type=Path, default=DATASET_DIR, help="thư mục dataset đầu ra")
    p.add_argument("--classes", nargs="*", help="tên class theo thứ tự id; bỏ trống thì đọc classes.txt")
    p.add_argument("--val", type=float, default=0.2, help="tỉ lệ tập val")
    p.add_argument("--test", type=float, default=0.0, help="tỉ lệ tập test")
    p.add_argument("--seed", type=int, default=42, help="seed khi trộn ảnh")
    p.add_argument("--overwrite", action="store_true", help="xóa dataset cũ trong thư mục đầu ra và tạo lại")


def run(args: argparse.Namespace) -> None:
    source = find_dataset(args.raw)

    if source.data_yaml:
        print(f"Dùng dataset đã chia sẵn: {source.data_yaml}")

        if args.classes:
            print("Cảnh báo: bỏ qua --classes vì data.yaml đã có tên class")

        data_yaml = link_dataset(source.data_yaml, args.out, overwrite=args.overwrite)
    else:
        config = SplitConfig(
            raw_dir=source.raw_dir,
            out_dir=args.out,
            classes=args.classes,
            val_ratio=args.val,
            test_ratio=args.test,
            seed=args.seed,
            overwrite=args.overwrite,
        )

        data_yaml = prepare_dataset(config)

    print(f"Đã tạo dataset: {data_yaml}")
