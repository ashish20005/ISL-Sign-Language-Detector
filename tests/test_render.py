"""Tests for src/render.py (checks drawing works; visual check is manual)."""

import numpy as np

import config
from src.render import draw_lines, draw_text, get_font


def test_font_file_exists():
    assert config.MALAYALAM_FONT.exists()


def test_draw_text_keeps_shape_and_changes_pixels():
    frame = np.zeros((120, 400, 3), dtype=np.uint8)
    out = draw_text(frame, "നന്ദി", (10, 10), size=40, malayalam=True)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert out.sum() > 0            # something was drawn


def test_empty_lines_are_skipped():
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    out = draw_lines(frame, [("", (0, 0), 20, (255, 255, 255), False)])
    assert out.sum() == 0


def test_malayalam_conjunct_is_shaped():
    """
    With proper shaping, "ന്ദ" (na + virama + da) becomes one conjunct glyph,
    so it is narrower than drawing the three characters side by side.
    Fails if Pillow's raqm engine is missing (see assets/README.md).
    """
    font = get_font(40, malayalam=True)
    shaped = font.getlength("ന്ദ")
    separate = font.getlength("ന") + font.getlength("്") + font.getlength("ദ")
    assert shaped < separate
