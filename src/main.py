"""Project CLI: python src/main.py {preprocess,train,infer,visualize} [options]"""

import argparse
import sys

import inference.cli
import preprocessing.cli
import train.cli
import visualization.cli

COMMANDS = {
    "preprocess": (preprocessing.cli, "Chia dữ liệu thô thành train/val/test"),
    "train": (train.cli, "Huấn luyện model, nhận mọi tham số train của Ultralytics"),
    "infer": (inference.cli, "Nhận diện trên ảnh, thư mục, video hoặc webcam"),
    "visualize": (visualization.cli, "Vẽ biểu đồ dataset, quá trình train và kết quả nhận diện"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Công cụ train và chạy YOLO")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, (module, description) in COMMANDS.items():
        # Reject abbreviated options instead of silently matching the wrong one.
        sub = subparsers.add_parser(
            name,
            help=description,
            description=description,
            allow_abbrev=False,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )

        module.add_arguments(sub)
        sub.set_defaults(run=module.run)

    return parser


def main() -> None:
    try:
        args = build_parser().parse_args()
        args.run(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        sys.exit(f"Lỗi: {error}")


if __name__ == "__main__":
    main()
