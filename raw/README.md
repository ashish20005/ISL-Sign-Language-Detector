# raw/ — downloaded sign-language videos

## Purpose
Original videos from public ISL datasets, used to add more vocabulary. They aren't used directly: `src/extract_from_videos.py` (Phase 6) runs them through the same **Landmarks** stage and saves the results into `data/`.

**These videos are not stored in git** (they are several GB). Download them yourself.

## Expected layout
```
raw/
└── include/
    └── <Category>/
        └── <Word>/
            ├── video1.mp4
            └── ...
```
The folder name of the word is the sign label; `--words` and a name mapping choose which ones to import.

## Sources
- **INCLUDE / INCLUDE-50** (AI4Bharat): https://zenodo.org/records/4010759, code at https://github.com/AI4Bharat/INCLUDE
- **Malayalam letter images** (team's own copy): `C:\Users\ashis\Downloads\image_data_2.zip`, 60 folders x 200 `.jpg` (`image_data_2/<letter>/<n>.jpg`). Unzipped (without the `image_data_2/` level) to `raw/malayalam_letters/<letter>/` (`config.MALAYALAM_LETTERS_DIR`); train with `src/train_letters.py --language malayalam`.
- **ISL-CSLTR** (stretch goal, sentence-level): https://data.mendeley.com/datasets/kcmpdxky7p/1
