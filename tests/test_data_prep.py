"""Tests for turning the labeled spreadsheet into train and test CSVs."""

import json
import sys

import pandas as pd
import pytest

from genz_slang.cli import main
from genz_slang.data_prep import (
    CATEGORY_SHEETS,
    fix_garbled_text,
    load_master_file,
    split_by_video,
)
from genz_slang.evaluation import load_labeled_csv


def write_master_file(path, rows_per_sheet: int = 4) -> None:
    """Write a small spreadsheet shaped like Master_file.xlsx (two videos per tab)."""
    with pd.ExcelWriter(path) as writer:
        for sheet in CATEGORY_SHEETS:
            rows = [
                {
                    "comment_id": f"{sheet}-{i}",
                    "video_id": f"{sheet}-video-{i % 2}",
                    "text": "no cap bro" if i % 2 else "great recipe",
                    "published_at": "2026-11-01T00:00:00Z",
                    "label": i % 2,
                }
                for i in range(rows_per_sheet)
            ]
            pd.DataFrame(rows).to_excel(writer, sheet_name=sheet, index=False)
        pd.DataFrame({"note": ["not data"]}).to_excel(writer, sheet_name="COMBINED", index=False)


def test_fix_garbled_text() -> None:
    """Repair mangled apostrophes and emojis without changing clean text."""
    assert fix_garbled_text("didnâ€™t") == "didn’t"
    assert fix_garbled_text("ðŸ˜‚") == "😂"
    assert fix_garbled_text("no cap 😭") == "no cap 😭"
    assert fix_garbled_text("café") == "café"


def test_load_master_file_separates_unusable_labels(tmp_path) -> None:
    """Keep 0/1 rows and set aside blank, '-' and other invalid labels."""
    path = tmp_path / "master.xlsx"
    write_master_file(path)
    sheet = pd.read_excel(path, sheet_name="Gaming")
    sheet["label"] = sheet["label"].astype(object)
    sheet.loc[0, "label"] = "-"
    sheet.loc[1, "label"] = 9
    sheet.loc[2, "label"] = None
    sheet.loc[3, "text"] = "   "
    with pd.ExcelWriter(path, mode="a", if_sheet_exists="replace") as writer:
        sheet.to_excel(writer, sheet_name="Gaming", index=False)

    labeled, needs_label = load_master_file(path)

    assert len(labeled) == 4 * (len(CATEGORY_SHEETS) - 1)
    assert set(labeled["label"]) == {0, 1}
    assert "Gaming" not in set(labeled["category"])
    assert len(needs_label) == 3  # the blank-text row is dropped entirely


def test_split_by_video_keeps_videos_apart() -> None:
    """No video appears in both the training and test parts."""
    frame = pd.DataFrame(
        {
            "video_id": [f"v{i % 10}" for i in range(100)],
            "text": ["text"] * 100,
            "label": [1 if i % 3 == 0 else 0 for i in range(100)],  # slang in every video
        }
    )
    train, test = split_by_video(frame, seed=1)
    assert len(train) + len(test) == 100
    assert set(train["video_id"]).isdisjoint(test["video_id"])
    assert test["label"].sum() > 0


def test_split_by_video_needs_five_videos() -> None:
    """Refuse to split when there are too few videos for a 20% test set."""
    frame = pd.DataFrame({"video_id": ["a", "b"], "text": ["x", "y"], "label": [0, 1]})
    with pytest.raises(ValueError):
        split_by_video(frame)


def test_prepare_data_cli(tmp_path, monkeypatch, capsys) -> None:
    """Write train/test CSVs that the training and evaluation commands accept."""
    path = tmp_path / "master.xlsx"
    write_master_file(path, rows_per_sheet=6)
    out = tmp_path / "processed"
    monkeypatch.setattr(
        sys, "argv", ["genz-slang", "prepare-data", "--xlsx", str(path), "--output-dir", str(out)]
    )

    main()
    counts = json.loads(capsys.readouterr().out)

    assert counts["labeled"] == 6 * len(CATEGORY_SHEETS)
    assert counts["train"] + counts["test"] == counts["labeled"]
    assert not (out / "needs_label.csv").exists()
    for name in ["labeled_sentences.csv", "train.csv", "test.csv"]:
        texts, labels = load_labeled_csv(str(out / name))
        assert len(texts) == len(labels) > 0
