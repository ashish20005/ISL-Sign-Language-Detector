"""
Display helper: draw English + Malayalam text onto OpenCV frames.

Pipeline position:  Capture -> Landmarks -> Recognition -> Mapping -> [Display]

Why not cv2.putText? OpenCV's built-in fonts only cover basic ASCII, so
Malayalam would come out as "?????". Instead we:
  1. convert the OpenCV frame (BGR NumPy array) to a Pillow image,
  2. draw the text with a real Malayalam font (Noto Sans Malayalam),
  3. convert back to a BGR NumPy array.

Malayalam also needs "text shaping": letters join into conjuncts (e.g. ന്ദ in
നന്ദി) and vowel signs move around the consonant. Pillow does this only when
its "raqm" layout engine is available. Without raqm the letters are drawn
one by one and look broken — use check_shaping() to find out.
"""

import os
import sys
import warnings
from functools import lru_cache
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def _enable_fribidi():
    """
    On Windows, Pillow's raqm engine needs the FriBiDi library, which Pillow
    does not ship. We bundle libfribidi-0.dll in assets/fribidi/ and make it
    findable here. This must run BEFORE Pillow's font module is imported.
    """
    if sys.platform != "win32" or not config.FRIBIDI_DIR.exists():
        return
    os.environ["PATH"] = str(config.FRIBIDI_DIR) + os.pathsep + os.environ["PATH"]
    os.add_dll_directory(str(config.FRIBIDI_DIR))


_enable_fribidi()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, features  # noqa: E402

# Latin text uses a common Windows/Linux font if one exists; otherwise the
# Malayalam font is used for English too (Noto Sans Malayalam also has Latin).
_LATIN_FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def check_shaping():
    """
    Report whether Pillow can shape complex scripts like Malayalam.

    Returns:
        True if the raqm layout engine is available, otherwise False.
    """
    return bool(features.check("raqm"))


def _layout_engine():
    """Pick the best available Pillow layout engine (raqm if possible)."""
    if check_shaping():
        return ImageFont.Layout.RAQM
    warnings.warn(
        "Pillow's raqm engine is not available: Malayalam conjuncts and vowel "
        "signs may render incorrectly. See assets/README.md for the fix.")
    return ImageFont.Layout.BASIC


@lru_cache(maxsize=32)
def get_font(size, malayalam=True):
    """
    Load (and cache) a TrueType font.

    Args:
        size: font size in pixels (int).
        malayalam: True -> Noto Sans Malayalam, False -> a Latin system font.
    Returns:
        PIL.ImageFont.FreeTypeFont
    Raises:
        FileNotFoundError if the Malayalam font file is missing.
    """
    engine = _layout_engine()
    if not malayalam:
        for path in _LATIN_FONT_CANDIDATES:
            if Path(path).exists():
                return ImageFont.truetype(path, size, layout_engine=engine)
    if not config.MALAYALAM_FONT.exists():
        raise FileNotFoundError(
            f"Malayalam font not found at {config.MALAYALAM_FONT}. "
            "See assets/README.md for where to download it.")
    return ImageFont.truetype(str(config.MALAYALAM_FONT), size,
                              layout_engine=engine)


def draw_text(frame_bgr, text, position, size=28, color=(255, 255, 255),
              malayalam=False, background=None, padding=6):
    """
    Draw one line of Unicode text on an OpenCV frame.

    Args:
        frame_bgr: BGR image (H, W, 3) uint8.
        text: string to draw (English or Malayalam).
        position: (x, y) of the top-left corner of the text, in pixels.
        size: font size in pixels.
        color: text colour as (B, G, R), same convention as OpenCV.
        malayalam: True to use the Malayalam font.
        background: optional (B, G, R) box colour behind the text, or None.
        padding: space in pixels between text and its background box.
    Returns:
        New BGR image (H, W, 3) uint8 with the text drawn.
    """
    return draw_lines(frame_bgr, [(text, position, size, color, malayalam)],
                      background=background, padding=padding)


def draw_lines(frame_bgr, lines, background=None, padding=6):
    """
    Draw several lines of text in one go (only one BGR<->Pillow conversion,
    which matters for keeping the live app fast).

    Args:
        frame_bgr: BGR image (H, W, 3) uint8.
        lines: list of (text, (x, y), size, (B, G, R), malayalam) tuples.
        background: optional (B, G, R) box colour drawn behind each line.
        padding: space in pixels around the text inside the box.
    Returns:
        New BGR image (H, W, 3) uint8 with all lines drawn.
    """
    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for text, (x, y), size, color, malayalam in lines:
        if not text:
            continue
        font = get_font(size, malayalam)
        if background is not None:
            left, top, right, bottom = draw.textbbox((x, y), text, font=font)
            draw.rectangle((left - padding, top - padding,
                            right + padding, bottom + padding),
                           fill=_bgr_to_rgb(background))
        draw.text((x, y), text, font=font, fill=_bgr_to_rgb(color))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def _bgr_to_rgb(color):
    """Swap an OpenCV (B, G, R) colour into Pillow's (R, G, B) order."""
    b, g, r = color
    return (r, g, b)


if __name__ == "__main__":
    # Quick visual check: python src/render.py  -> writes reports/render_test.png
    print("raqm (complex text shaping) available:", check_shaping())
    canvas = np.zeros((260, 760, 3), dtype=np.uint8)
    canvas = draw_lines(canvas, [
        ("Thank you  |  Hello  |  Help", (20, 20), 32, (255, 255, 255), False),
        ("നന്ദി", (20, 80), 40, (0, 255, 255), True),
        ("നമസ്കാരം", (160, 80), 40, (0, 255, 255), True),
        ("സഹായം", (420, 80), 40, (0, 255, 255), True),
        ("ക്ഷമിക്കണം  ഡോക്ടർ  കുടുംബം", (20, 160), 40, (0, 255, 0), True),
    ])
    out = config.REPORTS_DIR / "render_test.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), canvas)
    print("Saved", out)
