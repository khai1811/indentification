"""Training constants."""

import re

from paths import DATA_YAML, TRAIN_DIR

# Project defaults; all other parameters use the Ultralytics defaults.
PROJECT_DEFAULTS = {
    "model": "yolo11n.pt",
    "data": str(DATA_YAML),
    "project": str(TRAIN_DIR),
    "name": "exp",
}

# Present in args.yaml of previous runs; keeping them would overwrite old results.
IGNORED_FILE_KEYS = frozenset({"cfg", "mode", "resume", "save_dir"})

# Parameters Ultralytics allows changing on resume (BaseTrainer.check_resume).
RESUME_KEYS = frozenset(
    {
        "batch",
        "cache",
        "close_mosaic",
        "device",
        "freeze",
        "imgsz",
        "patience",
        "plots",
        "save_period",
        "time",
        "val",
        "workers",
    }
)

# Sections and keys in default.yaml that have no effect on training.
SKIP_SECTIONS = frozenset({"Export settings", "Tracker settings"})
SKIP_KEYS = frozenset(
    {
        "embed",
        "line_width",
        "mode",
        "retina_masks",
        "save_crop",
        "save_frames",
        "show",
        "show_boxes",
        "show_conf",
        "show_labels",
        "source",
        "stream_buffer",
        "vid_stride",
    }
)

# default.yaml syntax: "# Section name ---" and "key: value # (type) description".
SECTION_PATTERN = re.compile(r"^# ([A-Z][\w ./]*?)(?: -+)?$")
PARAM_PATTERN = re.compile(r"^(\w+):.*?# \(([^)]*)\) ?(.*)$")
