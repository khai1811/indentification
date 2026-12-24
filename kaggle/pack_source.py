"""Pack src/ and requirements.txt into the zip used by the Kaggle notebook."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

KAGGLE_DIR = Path(__file__).resolve().parent
ROOT = KAGGLE_DIR.parent
ARCHIVE = KAGGLE_DIR / "source" / "yolo-src.zip"


def main() -> None:
    files = [ROOT / "requirements.txt", *sorted((ROOT / "src").rglob("*.py"))]

    with ZipFile(ARCHIVE, "w", ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(ROOT))

    print(f"Đã đóng gói {len(files)} file vào {ARCHIVE}")


if __name__ == "__main__":
    main()
