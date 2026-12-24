"""Default project paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DATASET_DIR = ROOT / "data" / "processed"
DATA_YAML = DATASET_DIR / "data.yaml"
TRAIN_DIR = ROOT / "runs" / "train"
INFER_DIR = ROOT / "runs" / "infer"
CHARTS_DIR = ROOT / "runs" / "charts"
