"""Turn the team's labeled spreadsheet into clean train and test CSVs."""

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

LOGGER = logging.getLogger(__name__)

# Tabs in Master_file.xlsx that hold labeled comments. COMBINED is not read: it
# turned unlabeled rows into 0s and does not update when a category tab changes.
CATEGORY_SHEETS = [
    "Education",
    "Gaming",
    "LifestyleBeauty",
    "CookingDIY",
    "ComedyEntertainment",
]
OUTPUT_COLUMNS = ["comment_id", "video_id", "category", "text", "label"]


def fix_garbled_text(text: str) -> str:
    """Repair text mangled by a wrong encoding (e.g. "didnâ€™t" -> "didn’t")."""
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text  # not garbled, or not repairable


def load_master_file(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the category tabs and separate usable rows from rows that need a label.

    Returns ``(labeled, needs_label)``. ``labeled`` has the columns in
    ``OUTPUT_COLUMNS`` and only labels 0 and 1. ``needs_label`` holds rows whose
    label is blank or not 0/1 (e.g. "-" or 9), so the team can fix them.
    """
    frames = []
    for sheet in CATEGORY_SHEETS:
        # Columns A to E: comment_id, video_id, text, published_at, label
        frame = pd.read_excel(path, sheet_name=sheet, usecols="A:E")
        frame["category"] = sheet
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)

    data = data.dropna(subset=["text"])
    data["text"] = data["text"].astype(str).map(fix_garbled_text).str.strip()
    data = data[data["text"] != ""]

    # "-" and blanks become NaN, so they fail the 0/1 check below
    data["label"] = pd.to_numeric(data["label"], errors="coerce")
    is_valid = data["label"].isin([0, 1])

    labeled = data[is_valid].copy()
    labeled["label"] = labeled["label"].astype(int)
    needs_label = data[~is_valid]
    LOGGER.info("Loaded %d labeled comments from %d tabs", len(labeled), len(CATEGORY_SHEETS))
    if len(needs_label):
        LOGGER.warning("%d comments have a blank or invalid label", len(needs_label))
    return (
        labeled[OUTPUT_COLUMNS].reset_index(drop=True),
        needs_label[OUTPUT_COLUMNS].reset_index(drop=True),
    )


def split_by_video(frame: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out about 20% of comments for testing, keeping each video on one side.

    Comments from the same video share names and running jokes, so splitting by
    video tests whether the model works on videos it has never seen. The slang
    share is kept roughly equal in both parts. The same seed gives the same split.
    """
    if frame["video_id"].nunique() < 5:
        raise ValueError("Splitting by video requires at least five videos")
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_rows, test_rows = next(folds.split(frame, frame["label"], groups=frame["video_id"]))
    train = frame.iloc[train_rows].reset_index(drop=True)
    test = frame.iloc[test_rows].reset_index(drop=True)
    LOGGER.info(
        "Split by video: %d train comments (%d videos), %d test comments (%d videos)",
        len(train),
        train["video_id"].nunique(),
        len(test),
        test["video_id"].nunique(),
    )
    return train, test


def prepare_data(
    xlsx_path: str | Path, output_dir: str | Path, seed: int = 42
) -> dict[str, int | float]:
    """Write labeled_sentences.csv, train.csv, test.csv (and needs_label.csv if needed).

    Returns counts describing what was written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labeled, needs_label = load_master_file(xlsx_path)
    train, test = split_by_video(labeled, seed=seed)

    labeled.to_csv(output_dir / "labeled_sentences.csv", index=False)
    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)
    if len(needs_label):
        needs_label.to_csv(output_dir / "needs_label.csv", index=False)
    LOGGER.info("Wrote processed CSVs to %s", output_dir)

    return {
        "labeled": len(labeled),
        "slang_share": round(float(labeled["label"].mean()), 3),
        "needs_label": len(needs_label),
        "train": len(train),
        "train_videos": int(train["video_id"].nunique()),
        "test": len(test),
        "test_videos": int(test["video_id"].nunique()),
        "test_slang": int(test["label"].sum()),
    }
