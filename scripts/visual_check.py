#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image


def page_texts(pdf_path: Path) -> list[str]:
    completed = subprocess.run(
        ["pdftotext", str(pdf_path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.split("\f")


def ink_ratio(image_path: Path) -> float:
    image = Image.open(image_path).convert("L")
    pixels = image.load()
    width, height = image.size
    dark = 0
    total = width * height
    for y in range(height):
        for x in range(width):
            if pixels[x, y] < 245:
                dark += 1
    return dark / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob(f"{pdf_path.stem}-*.png"):
        stale.unlink()
    prefix = output_dir / pdf_path.stem
    subprocess.run(
        ["pdftoppm", "-png", str(pdf_path), str(prefix)],
        check=True,
    )
    image_paths = sorted(output_dir.glob(f"{pdf_path.stem}-*.png"))
    page_strings = page_texts(pdf_path)
    pages = []
    flagged_pages = []
    for index, image_path in enumerate(image_paths, start=1):
        text = page_strings[index - 1] if index - 1 < len(page_strings) else ""
        page = {
            "page_number": index,
            "image_path": str(image_path),
            "ink_ratio": ink_ratio(image_path),
            "contains_float_caption": bool("Figure " in text or "Table " in text),
        }
        if page["contains_float_caption"] and page["ink_ratio"] < 0.03:
            page["issue"] = "low_ink_float_page"
            flagged_pages.append(page)
        pages.append(page)
    report = {
        "pdf": str(pdf_path),
        "pages_rendered": len(image_paths),
        "rendered_images": [str(path) for path in image_paths],
        "pages": pages,
        "flagged_pages": flagged_pages,
        "status": "ok" if not flagged_pages else "issues_detected",
    }
    (output_dir / "visual_check.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
