# Data sources and reproducibility log

No data is committed to this repository. `python -m genz_slang.download_data --prepare` downloads every file below from Google Drive into `data/raw/` and writes the processed splits to `data/processed/`. Avoid committing raw third-party text without permission.

| Source | URL / owner | Access permission & terms | Retrieval date/version | Use | Local filename |
|---|---|---|---|---|---|
| Labeled YouTube comments | [Google Sheet](https://docs.google.com/spreadsheets/d/1qF3w5H3A_3ff9xXNSIG_N3gPcUZPz_IXvJejO3OLznc) / project team | Shared as "anyone with the link can view" | TODO | Training and test data (2,000 labeled comments) | `data/raw/Master_file.xlsx` |
| Slang dictionary | [Google Drive file](https://drive.google.com/file/d/1CM9yshWIr4N_qA_FuMB5Na-In0GnZI-u) / original source: TODO | TODO | TODO | Keyword baseline and app (145 terms) | `data/raw/slang_dictionary.csv` |
| Emoji dictionary | [Google Drive file](https://drive.google.com/file/d/10GQsm5YWTlzeY196J0VKmH2ARbiZvOkD) / original source: TODO | TODO | TODO | Keyword baseline and app (73 emojis) | `data/raw/emoji_dictionary.csv` |
| YouTube comments (raw) | YouTube Data API v3, collected with `collection.py` | YouTube API Terms of Service | TODO | Source of the comments that were labeled | `data/raw/youtube_comments.csv` (excluded) |

## Dataset summary

| Item | Value |
|---|---|
| Labeled comments | 2,000 (14.3% contain Gen-Z slang) |
| Video categories | Education, Gaming, LifestyleBeauty, CookingDIY, ComedyEntertainment |
| Train split | 1,589 comments from 33 videos |
| Test split | 411 comments from 8 videos (59 contain slang) |
| Split method | `StratifiedGroupKFold` grouped by `video_id`, seed 42 (`data_prep.split_by_video`) |
| Combined dictionary | 218 entries (`data/raw/combined_dictionary.csv`) |

## Still to document

- **Video selection:** TODO. How the videos in each category were chosen.
- **Collection dates:** TODO. When the comments were retrieved from the YouTube API.
- **Labeling procedure:** TODO. Who labeled each tab and how disagreements were resolved (see `docs/annotation_guidelines.md`).
- **Dictionary origin:** TODO. Where the slang and emoji dictionaries were originally obtained, and their license.

Do not put API keys or tokens in this file.
