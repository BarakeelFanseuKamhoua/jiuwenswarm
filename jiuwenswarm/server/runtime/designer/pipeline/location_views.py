# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Make and identify scene bearings from a verified generated environment image."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, PngImagePlugin

logger = logging.getLogger(__name__)
PANORAMA_PROMPT = (
    "Create ONE continuous 360-degree equirectangular panorama of the empty location from one "
    "central standing viewpoint. Map longitude across the full image. At the middle is the "
    "front landmark. At three quarters is the right wall. At both edges is what was BEHIND "
    "the original camera. At one quarter is the left wall. Put the horizon at mid-height. "
    "The left and right edges join. Place every fixed landmark just once. No panel divisions, "
    "collage, labels, borders, people, portable story props or camera equipment. The software "
    "will project overlapping front, right, back and left camera views from this source. "
    "Use the following description for contents and style."
)
BEARINGS_PROMPT = (
    "Draw one rectangular location sheet divided exactly in half both ways, edge to edge. "
    "Four ordinary perspective photographs taken from the SAME camera point and height: "
    "top left faces front, top right looks 90 degrees right, bottom left shows what was BEHIND "
    "the original camera, bottom right looks 90 degrees left. Each photograph covers a little "
    "over 90 degrees so adjacent views share the same corner. Straight verticals and horizon. "
    "Anchor each wall to its own landmark, visible only in bearings facing it. Preserve empty "
    "floor and walkways as clear surfaces. No labels, gutters, people, or movable story props. "
    "The four panels are cropped individually for the video camera. Use the description below."
)
_LAYOUT_KEY = "workswarm_scene_layout"


def verified_bearings(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            return image.info.get(_LAYOUT_KEY) == "four_bearings"
    except (OSError, ValueError):
        return False


def _perspective_sheet(source: Image.Image) -> Image.Image:
    """Project 108-degree views with periodic sampling at the panorama seam."""
    import numpy as np

    pixels = np.asarray(source.convert("RGB"))
    h, w = pixels.shape[:2]
    width = min(960, max(128, w // 3))
    height = max(1, round(width * 9 / 16))
    scale = np.tan(np.deg2rad(54))
    x = ((np.arange(width) + .5) * 2 / width - 1) * scale
    y = (1 - (np.arange(height) + .5) * 2 / height)[:, None] * scale * height / width
    latitude = np.arctan2(y, np.sqrt(1 + x * x))
    v = np.clip((.5 - latitude / np.pi) * h - .5, 0, h - 1)
    y0 = v.astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    fy = (v - y0)[..., None]
    sheet = Image.new("RGB", (width * 2, height * 2))
    for index in range(4):
        u = ((.5 + index / 4 + np.arctan(x) / (2 * np.pi)) * w - .5) % w
        x0 = u.astype(int)
        x1 = (x0 + 1) % w
        fx = (u - x0)[:, None]
        top = pixels[y0, x0] * (1 - fx) + pixels[y0, x1] * fx
        bottom = pixels[y1, x0] * (1 - fx) + pixels[y1, x1] * fx
        tile = Image.fromarray(np.rint(top * (1 - fy) + bottom * fy).astype("uint8"))
        sheet.paste(tile, ((index % 2) * width, (index // 2) * height))
    return sheet


def _save_verified_card(path: Path, projection: str) -> Path:
    with Image.open(path) as image:
        import numpy as np

        sample = np.asarray(image.convert("RGB").resize((160, 80)), dtype=float)
        verified = False
        if projection == "PANORAMA":
            # A strong discontinuity at the meridian would split the reverse view.
            seam_error = np.abs(sample[:, :1] - sample[:, -1:]).mean()
            verified = seam_error <= 45
            sheet = _perspective_sheet(image)
        else:
            tiles = [sample[y:y + 40, x:x + 80] for y in (0, 40) for x in (0, 80)]
            verified = projection == "GRID" and all(
                np.abs(a - b).mean() >= 10 for i, a in enumerate(tiles) for b in tiles[i + 1:]
            )
            sheet = image.convert("RGB")
        metadata = PngImagePlugin.PngInfo()
        if verified:
            metadata.add_text(_LAYOUT_KEY, "four_bearings")
        else:
            # A usable forward photograph survives a bad seam or repeated panels.
            sheet = sheet.crop((0, 0, max(1, sheet.width // 2), max(1, sheet.height // 2)))
        with NamedTemporaryFile(dir=path.parent, prefix="location_bearings_" if verified else "location_front_", suffix=".png",
                                delete=False) as output:
            sheet.save(output, "PNG", pnginfo=metadata)
            card = Path(output.name)
        if not verified and projection in {"GRID", "UNVERIFIED_GRID"}:
            # The grid can still contain a usable side or reverse among repeated views.
            # Keep it separate from the forward-only reference actually sent to video.
            options = image.convert("RGB")
            options.thumbnail((1920, 1920))
            options.save(card.with_suffix(".candidates.jpg"), "JPEG", quality=92)
        return card


async def finish_location_card(ctx, path: Path, prompt: str) -> Path:
    if not prompt.startswith((BEARINGS_PROMPT, PANORAMA_PROMPT)) or not path.is_file():
        return path
    from jiuwenswarm.server.runtime.designer.pipeline.scene_continuity import continuity_vision

    try:
        classification = await continuity_vision(
            ctx, "Inspect the attached pixels. Classify only the rendering actually present. "
            "PANORAMA requires a continuous spherical 360-degree image with visibly distinct walls "
            "or surroundings along its horizon and a wraparound seam. A wide rectilinear photograph "
            "is SINGLE. GRID requires exactly four edge-to-edge quadrants, distinct front/right/back/left "
            "bearings, and agreeing shared landmarks. If there are exactly four edge-to-edge quadrants "
            "but they repeat views or disagree on landmarks answer UNVERIFIED_GRID. "
            "Classify an ordinary single picture as SINGLE. Answer with just the classification.",
            "Classify this generated empty environment.", [str(path)],
        )
        kind = classification.strip().upper()
        if kind in {"PANORAMA", "GRID", "UNVERIFIED_GRID"}:
            return await asyncio.to_thread(_save_verified_card, path, kind)
    except Exception:
        logger.warning("Could not verify location bearings for %s; using the original image", path, exc_info=True)
    return path
