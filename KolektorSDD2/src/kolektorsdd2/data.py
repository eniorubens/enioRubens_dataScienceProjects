"""Read ZIP members and resize image-mask pairs for the feasibility study."""

import csv
import io
import json
from pathlib import Path

from PIL import Image

ARCHIVE = Path("data/raw/KolektorSDD2.zip")
OUTPUT = Path("outputs/pre_analise")
SIZES = ((96, 256), (160, 448))  # width, height


def read_image(archive, member):
    """Decode a ZIP member in memory and retain its original pixel mode."""
    with Image.open(io.BytesIO(archive.read(member))) as image:
        image.load()
        return image.copy(), image.format


def letterbox(image, size, resampling):
    """Fit the full frame to a canvas with centered zero padding."""
    scale = min(size[0] / image.width, size[1] / image.height)
    width = max(1, round(scale * image.width))
    height = max(1, round(scale * image.height))
    canvas = Image.new(image.mode, size)
    canvas.paste(
        image.resize((width, height), resampling),
        ((size[0] - width) // 2, (size[1] - height) // 2),
    )
    return canvas


def write_csv(path, rows, fields=None):
    """Write CSV with explicit newline handling on Windows."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    """Write human-readable UTF-8 JSON."""
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
