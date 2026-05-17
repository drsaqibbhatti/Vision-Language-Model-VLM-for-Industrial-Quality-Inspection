from __future__ import annotations

from pathlib import Path
from PIL import Image
import numpy as np
import cv2


def load_image_rgb(path: str | Path) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return image


def pil_to_cv2(image: Image.Image) -> np.ndarray:
    arr = np.array(image.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bbox_location_words(bbox: list[int], width: int, height: int) -> str:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    horizontal = "left" if cx < width / 3 else "right" if cx > 2 * width / 3 else "center"
    vertical = "top" if cy < height / 3 else "bottom" if cy > 2 * height / 3 else "middle"
    edge_margin = 0.12 * min(width, height)
    near_edge = x1 < edge_margin or y1 < edge_margin or x2 > width - edge_margin or y2 > height - edge_margin
    suffix = " near the edge" if near_edge else ""
    return f"{vertical}-{horizontal}{suffix}"
