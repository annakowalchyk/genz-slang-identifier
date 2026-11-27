"""CLI parser smoke tests."""

import json
import sys

import pandas as pd

from genz_slang.cli import build_parser, main
from genz_slang.naive_bayes import load_model


def test_status_command_parses() -> None:
    """Recognize the starter status subcommand."""
    assert build_parser().parse_args(["status"]).command == "status"


def test_evaluate_baseline_cli(tmp_path, monkeypatch, capsys) -> None:
    """Verify that keyword baseline evaluation returns comprehensive metrics."""
    csv_path = tmp_path / "test.csv"
    lexicon_path = tmp_path / "lexicon.csv"

    pd.DataFrame(
        {
            "text": ["no cap!", "Thank you"],
            "label": [1, 0],
        }
    ).to_csv(csv_path, index=False)

    pd.DataFrame({"term": ["no cap"]}).to_csv(lexicon_path, index=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "genz-slang",
            "evaluate-baseline",
            "--csv",
            str(csv_path),
            "--lexicon",
            str(lexicon_path),
        ],
    )

    main()
    scores = json.loads(capsys.readouterr().out)

    assert scores["accuracy"] == 1.0
    assert scores["f1"] == 1.0
    assert scores["macro_f1"] == 1.0
    assert scores["confusion_matrix"] == [[1, 0], [0, 1]]
    assert "classification_report" in scores


def test_evaluate_nb_cli(tmp_path, monkeypatch, capsys) -> None:
    """Verify Naive Bayes training and comprehensive evaluation."""
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    model_path = tmp_path / "model.joblib"

    pd.DataFrame(
        {
            "text": ["no cap", "slay", "thank you", "good morning"],
            "label": [1, 1, 0, 0],
        }
    ).to_csv(train_path, index=False)

    pd.DataFrame(
        {
            "text": ["slay!", "thank you very much"],
            "label": [1, 0],
        }
    ).to_csv(test_path, index=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "genz-slang",
            "train-nb",
            "--csv",
            str(train_path),
            "--output",
            str(model_path),
        ],
    )

    main()
    assert model_path.exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "genz-slang",
            "evaluate-nb",
            "--csv",
            str(test_path),
            "--model",
            str(model_path),
        ],
    )

    main()
    scores = json.loads(capsys.readouterr().out)

    assert "precision" in scores
    assert "recall" in scores
    assert "f1" in scores
    assert "accuracy" in scores
    assert "macro_f1" in scores
    assert "weighted_f1" in scores
    assert "confusion_matrix" in scores
    assert "classification_report" in scores


def test_evaluate_majority_cli(tmp_path, monkeypatch, capsys) -> None:
    """Verify majority-class evaluation through the CLI."""
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    pd.DataFrame(
        {
            "text": ["A", "B", "C", "D"],
            "label": [0, 0, 0, 1],
        }
    ).to_csv(train_path, index=False)

    pd.DataFrame(
        {
            "text": ["E", "F", "G"],
            "label": [0, 0, 1],
        }
    ).to_csv(test_path, index=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "genz-slang",
            "evaluate-majority",
            "--train-csv",
            str(train_path),
            "--test-csv",
            str(test_path),
        ],
    )

    main()
    scores = json.loads(capsys.readouterr().out)

    assert scores["f1"] == 0.0
    assert scores["recall"] == 0.0
    assert scores["confusion_matrix"] == [[2, 0], [1, 0]]
    assert "classification_report" in scores


def test_train_nb_cli_custom_options(tmp_path, monkeypatch) -> None:
    """Verify that CLI training applies custom n-grams and class priors."""
    csv_path = tmp_path / "train.csv"
    model_path = tmp_path / "model.joblib"

    pd.DataFrame(
        {
            "text": ["thank you", "great video", "very helpful", "no cap"],
            "label": [0, 0, 0, 1],
        }
    ).to_csv(csv_path, index=False)

    monkeypatch.setattr(
        "sys.argv",
        [
            "genz-slang",
            "train-nb",
            "--csv",
            str(csv_path),
            "--output",
            str(model_path),
            "--alpha",
            "0.3",
            "--ngram-range",
            "both",
            "--uniform-prior",
        ],
    )

    main()

    assert model_path.exists()

    model = load_model(model_path)
    vectorizer = model.named_steps["counts"]
    classifier = model.named_steps["classifier"]

    assert vectorizer.ngram_range == (1, 2)
    assert classifier.alpha == 0.3
    assert classifier.fit_prior is False

    features = vectorizer.get_feature_names_out()
    assert "cap" in features
    assert "no cap" in features
