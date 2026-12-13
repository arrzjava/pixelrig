"""Export: real-size PNG, scaled preview with grid, spritesheet, JSON, GIF and review sheets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PREVIEW_BACKGROUND = (30, 30, 36)
PREVIEW_GRID = (58, 58, 69)


def save_png(rgba: np.ndarray, path: str | Path) -> Path:
    """Saves the RGBA array (H, W, 4, uint8) at real size."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(path)
    return path


def upscale_with_grid(rgba: np.ndarray, scale: int) -> np.ndarray:
    """Scales up by pixel repetition (no interpolation) and draws a thin grid.

    Transparent pixels become the dark preview background. The result is opaque RGB.
    """
    big = np.repeat(np.repeat(rgba, scale, axis=0), scale, axis=1)
    out = big[:, :, :3].copy()
    out[big[:, :, 3] == 0] = PREVIEW_BACKGROUND
    height, width = out.shape[:2]
    for k in range(0, height, scale):
        out[k, :] = PREVIEW_GRID
    for k in range(0, width, scale):
        out[:, k] = PREVIEW_GRID
    out[height - 1, :] = PREVIEW_GRID
    out[:, width - 1] = PREVIEW_GRID
    return out


def save_preview(rgba: np.ndarray, path: str | Path, scale: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(upscale_with_grid(rgba, scale), "RGB").save(path)
    return path


# --------------------------------------------------------------------------
# animation: spritesheet, JSON, GIF and review strip
# --------------------------------------------------------------------------

STRIP_BACKGROUND = (18, 18, 22)
STRIP_TEXT = (225, 225, 235)
LABEL_HEIGHT = 30
STRIP_GAP = 8


def save_spritesheet(frames: list[np.ndarray], path: str | Path) -> Path:
    """RGBA frames side by side, left to right, at real size."""
    return save_png(np.concatenate(frames, axis=1), path)


def save_json(data: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def upscale(rgba: np.ndarray, scale: int) -> np.ndarray:
    """Scales up by pixel repetition, no grid, over the dark preview background (opaque RGB)."""
    big = np.repeat(np.repeat(rgba, scale, axis=0), scale, axis=1)
    out = big[:, :, :3].copy()
    out[big[:, :, 3] == 0] = PREVIEW_BACKGROUND
    return out


def save_gif(frames: list[np.ndarray], path: str | Path, fps: float, scale: int, loop: bool) -> Path:
    """Scaled GIF without grid. The GIF palette is exactly the set of colors used, no dithering."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(upscale(f, scale), "RGB") for f in frames]
    colors = np.unique(np.concatenate([np.asarray(img).reshape(-1, 3) for img in images]), axis=0)
    flat = colors.flatten().tolist()
    palette = Image.new("P", (1, 1))
    palette.putpalette(flat + [0] * (768 - len(flat)))
    indexed = [img.quantize(palette=palette, dither=Image.Dither.NONE) for img in images]
    extra = {"loop": 0} if loop else {}
    indexed[0].save(
        path,
        save_all=True,
        append_images=indexed[1:],
        duration=round(1000 / fps),
        disposal=1,
        **extra,
    )
    return path


def save_strip(frames: list[np.ndarray], path: str | Path, scale: int) -> Path:
    """Review strip: all frames side by side, scaled with grid, each with its number."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scaled = [upscale_with_grid(f, scale) for f in frames]
    height, width = scaled[0].shape[:2]
    total = len(scaled) * width + (len(scaled) + 1) * STRIP_GAP
    strip = Image.new("RGB", (total, height + LABEL_HEIGHT + 2 * STRIP_GAP), STRIP_BACKGROUND)
    font = ImageFont.load_default(size=20)
    draw = ImageDraw.Draw(strip)
    for i, frame in enumerate(scaled):
        x = STRIP_GAP + i * (width + STRIP_GAP)
        strip.paste(Image.fromarray(frame, "RGB"), (x, LABEL_HEIGHT + STRIP_GAP))
        draw.text((x + width // 2, LABEL_HEIGHT // 2 + 2), str(i), fill=STRIP_TEXT, font=font, anchor="mm")
    strip.save(path)
    return path


REVIEW_TITLES = ("approved", "new")


def save_review(reference: list[np.ndarray], new: list[np.ndarray], path: str | Path, scale: int) -> Path:
    """One row per frame: the reference on the left and the new result on the right, scaled with grid.

    A frame that exists on one side only is left blank on the other.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = upscale_with_grid(new[0], scale).shape[:2]
    rows = max(len(reference), len(new))
    total = (2 * width + 3 * STRIP_GAP, LABEL_HEIGHT + rows * (height + STRIP_GAP) + STRIP_GAP)
    sheet = Image.new("RGB", total, STRIP_BACKGROUND)
    font = ImageFont.load_default(size=20)
    draw = ImageDraw.Draw(sheet)
    for column, (title, frames) in enumerate(zip(REVIEW_TITLES, (reference, new))):
        x = STRIP_GAP + column * (width + STRIP_GAP)
        draw.text((x + width // 2, LABEL_HEIGHT // 2 + 2), title, fill=STRIP_TEXT, font=font, anchor="mm")
        for i, frame in enumerate(frames):
            y = LABEL_HEIGHT + i * (height + STRIP_GAP)
            sheet.paste(Image.fromarray(upscale_with_grid(frame, scale), "RGB"), (x, y))
            draw.text((x + 6, y + 4), str(i), fill=STRIP_TEXT, font=font)
    sheet.save(path)
    return path
