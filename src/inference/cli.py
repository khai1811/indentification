"""CLI options for the infer command."""

import argparse
from pathlib import Path

from inference.predictor import InferenceConfig, run_inference


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--weights", type=Path, required=True, help="file trọng số .pt")
    p.add_argument(
        "--source", required=True, help="ảnh, thư mục, video, URL, 0 cho webcam, hoặc data.yaml để lấy ảnh val"
    )
    p.add_argument("--conf", type=float, default=0.25, help="ngưỡng confidence")
    p.add_argument("--iou", type=float, default=0.7, help="ngưỡng IoU của NMS")
    p.add_argument("--imgsz", type=int, default=640, help="kích thước ảnh")
    p.add_argument("--device", help="cpu, mps, 0...; bỏ trống thì tự chọn")
    p.add_argument("--name", default="exp", help="tên lần chạy")
    p.add_argument("--exist-ok", action="store_true", help="ghi vào thư mục cũ thay vì tạo exp-2, exp-3...")
    p.add_argument("--limit", type=int, help="số ảnh val tối đa khi --source là data.yaml")
    p.add_argument("--save-txt", action="store_true", help="lưu thêm nhãn dạng YOLO")
    p.add_argument("--show", action="store_true", help="hiện cửa sổ kết quả")


def run(args: argparse.Namespace) -> None:
    config = InferenceConfig(
        weights=args.weights,
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        name=args.name,
        exist_ok=args.exist_ok,
        limit=args.limit,
        save_txt=args.save_txt,
        show=args.show,
    )

    print(f"Kết quả: {run_inference(config)}")
