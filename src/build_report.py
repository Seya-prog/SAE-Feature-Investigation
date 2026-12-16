"""Compile report/report.typ to report/report.pdf."""

import argparse
from pathlib import Path
import typst

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "report"
TYP_PATH = REPORT_DIR / "report.typ"
PDF_PATH = REPORT_DIR / "report.pdf"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Also render page PNG previews.")
    args = parser.parse_args()

    pdf_bytes = typst.compile(str(TYP_PATH), root=str(ROOT))
    PDF_PATH.write_bytes(pdf_bytes)

    png_pages = typst.compile(str(TYP_PATH), root=str(ROOT), format="png", ppi=144)
    if isinstance(png_pages, bytes):
        png_pages = [png_pages]
    if args.preview:
        preview_dir = REPORT_DIR / "_preview"
        preview_dir.mkdir(exist_ok=True)
        for old in preview_dir.glob("page_*.png"):
            old.unlink()
        for i, img_bytes in enumerate(png_pages, start=1):
            (preview_dir / f"page_{i}.png").write_bytes(img_bytes)

    print(f"Compiled {PDF_PATH} ({len(pdf_bytes)/1024:.1f} KB, {len(png_pages)} pages)")


if __name__ == "__main__":
    main()
