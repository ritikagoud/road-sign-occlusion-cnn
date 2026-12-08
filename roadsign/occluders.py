"""Deterministic synthetic occluders: leaves, mud, spray paint and stickers.

Occlusion masks cover roughly 8–55% of the sign crop. The four variants are
generated from random seeds; use different seeds for train/val/test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

KINDS = ("leaf", "mud", "graffiti", "sticker")


@dataclass(frozen=True)
class Occlusion:
    image: np.ndarray
    coverage: float
    kind: str


def apply_occlusion(image: np.ndarray, rng: np.random.Generator,
                    kind: str | None = None) -> Occlusion:
    """Overlay a randomly drawn obstruction onto a 32x32 RGB uint8 image."""
    if image.shape != (32, 32, 3):
        raise ValueError("Expected RGB image of shape (32, 32, 3)")
    if kind is None:
        kind = KINDS[int(rng.integers(len(KINDS)))]
    if kind not in KINDS:
        raise ValueError(f"Unknown occluder: {kind}")

    scale = 4
    size = 32 * scale
    background = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(background, "RGBA")
    for _ in range(100):
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        painter = ImageDraw.Draw(canvas, "RGBA")
        if kind == "leaf":
            for _ in range(int(rng.integers(1, 4))):
                cx, cy = rng.integers(0, size, 2)
                rx, ry = int(rng.integers(20, 46)), int(rng.integers(8, 18))
                points = []
                angle = float(rng.uniform(-np.pi, np.pi))
                for theta in np.linspace(0, 2 * np.pi, 22):
                    x, y = rx * np.cos(theta), ry * np.sin(theta)
                    points.append((int(cx + x * np.cos(angle) - y * np.sin(angle)),
                                   int(cy + x * np.sin(angle) + y * np.cos(angle))))
                green = (int(rng.integers(40, 120)), int(rng.integers(100, 175)),
                         int(rng.integers(20, 90)), 240)
                painter.polygon(points, fill=green)
                painter.line([(cx - rx, cy), (cx + rx, cy)], fill=(60, 72, 20, 245), width=2)
        elif kind == "mud":
            for _ in range(int(rng.integers(3, 9))):
                cx, cy = rng.integers(0, size, 2)
                radius = int(rng.integers(8, 30))
                brown = (int(rng.integers(70, 130)), int(rng.integers(45, 90)),
                         int(rng.integers(20, 55)), int(rng.integers(190, 255)))
                painter.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=brown)
            canvas = canvas.filter(ImageFilter.GaussianBlur(radius=2))
        elif kind == "graffiti":
            colour = [(235, 40, 40, 240), (20, 20, 20, 240), (30, 80, 220, 240),
                      (255, 235, 35, 240)][int(rng.integers(4))]
            for _ in range(int(rng.integers(2, 5))):
                pts = [tuple(map(int, rng.integers(0, size, 2))) for _ in range(3)]
                painter.line(pts, fill=colour, width=int(rng.integers(8, 21)), joint="curve")
            canvas = canvas.filter(ImageFilter.GaussianBlur(radius=1))
        elif kind == "sticker":
            cx, cy = rng.integers(20, size - 20, 2)
            w, h = rng.integers(25, 57, 2)
            colour = [(245, 245, 235, 255), (255, 210, 15, 255),
                      (30, 70, 200, 255)][int(rng.integers(3))]
            painter.rounded_rectangle((cx - w, cy - h, cx + w, cy + h),
                                      radius=5, fill=colour)
            painter.line((cx - w // 2, cy, cx + w // 2, cy), fill=(30, 30, 30, 255), width=4)
        small = canvas.resize((32, 32), Image.Resampling.LANCZOS)
        alpha = np.asarray(small)[..., 3].astype(np.float32) / 255
        coverage = float((alpha > 0.5).mean())
        if 0.08 <= coverage <= 0.55:
            src = np.asarray(small, dtype=np.float32)
            a = src[..., 3:4] / 255
            blended = image.astype(np.float32) * (1 - a) + src[..., :3] * a
            return Occlusion(np.clip(np.rint(blended), 0, 255).astype(np.uint8),
                             coverage, kind)
    raise RuntimeError(f"Unable to create valid {kind} occluder after 100 attempts")


def paired_batch(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interleave clean and occluded copies and return (images, classes, occlusion labels)."""
    rng = np.random.default_rng(seed)
    images = np.empty((2 * len(x), 32, 32, 3), dtype=np.uint8)
    images[::2] = x
    for i, image in enumerate(x):
        images[2 * i + 1] = apply_occlusion(image, rng).image
    return images, np.repeat(y, 2), np.tile([0, 1], len(x)).astype(np.int64)
