# assets/ — fonts and other static files

## Purpose
Files the **Display** stage needs that aren't code. At the moment that's the Malayalam font used to draw subtitles.

## Contents
| File | One-line description |
|---|---|
| `fonts/NotoSansMalayalam-Regular.ttf` | Google's Noto Sans Malayalam font (free, SIL Open Font License), used by `src/render.py` for Malayalam text. |
| `fribidi/libfribidi-0.dll` | The FriBiDi text library (Windows, 64-bit). Pillow needs it to switch on its raqm engine, which shapes Malayalam correctly. It is loaded automatically by `src/render.py`. |
| `fribidi/COPYING` | FriBiDi's licence (LGPL-2.1). We use the library unmodified, which the licence allows. |

## Where the font came from
https://github.com/notofonts/notofonts.github.io (`fonts/NotoSansMalayalam/hinted/ttf/`). If it is missing, download `NotoSansMalayalam-Regular.ttf` from there or from https://fonts.google.com/noto/specimen/Noto+Sans+Malayalam and place it in `assets/fonts/`.

## Malayalam shaping check
Malayalam letters must be *shaped*: conjuncts like ന്ദ and vowel signs need to join correctly. Pillow does this with its **raqm** engine. Check it with:
```
.venv\Scripts\python -c "from PIL import features; print(features.check('raqm'))"
```
Run it **after** `import src.render`, because that import is what makes the bundled DLL findable:
```
.venv\Scripts\python -c "import src.render as r; print(r.check_shaping())"
```
- `True`: everything is fine. This is the result on our Windows laptop.
- `False`: Malayalam may look broken. On Windows, Pillow ships raqm but not FriBiDi, so make sure `assets/fribidi/libfribidi-0.dll` exists. It came from the MSYS2 package `mingw-w64-ucrt-x86_64-fribidi-1.0.17` at https://mirror.msys2.org/mingw/ucrt64/ and depends only on standard Windows libraries. On Linux, install `libraqm` with the package manager instead.

**Visual check:** `.venv\Scripts\python src\render.py` writes `reports/render_test.png`. Conjuncts such as ന്ദി, സ്കാ and ക്ഷ should appear as joined letters.
