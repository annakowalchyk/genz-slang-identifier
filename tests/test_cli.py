"""CLI parser smoke tests."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from genz_slang.cli import build_parser, main
from genz_slang.naive_bayes import load_model
from genz_slang.transformer import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_NAME,
    TransformerConfig,
)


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


def test_train_transformer_cli_defaults() -> None:
    """Verify default transformer training arguments."""
    args = build_parser().parse_args(
        [
            "train-transformer",
            "--csv",
            "train.csv",
            "--output",
            "transformer_model",
        ]
    )

    assert args.command == "train-transformer"
    assert args.model_name == DEFAULT_MODEL_NAME
    assert args.max_length == DEFAULT_MAX_LENGTH
    assert args.learning_rate == 2e-5
    assert args.batch_size == 8
    assert args.epochs == 3
    assert args.weight_decay == 0.01
    assert args.seed == 42
    assert args.class_weights is False


def test_train_transformer_cli_custom_options() -> None:
    """Verify that custom transformer training arguments are parsed."""
    args = build_parser().parse_args(
        [
            "train-transformer",
            "--csv",
            "train.csv",
            "--output",
            "transformer_model",
            "--model-name",
            "roberta-base",
            "--max-length",
            "64",
            "--learning-rate",
            "0.00003",
            "--batch-size",
            "16",
            "--epochs",
            "5",
            "--weight-decay",
            "0.02",
            "--seed",
            "123",
            "--class-weights",
        ]
    )

    assert args.command == "train-transformer"
    assert args.model_name == "roberta-base"
    assert args.max_length == 64
    assert args.learning_rate == 3e-5
    assert args.batch_size == 16
    assert args.epochs == 5
    assert args.weight_decay == 0.02
    assert args.seed == 123
    assert args.class_weights is True


def test_evaluate_transformer_cli_defaults() -> None:
    """Verify default transformer evaluation arguments."""
    args = build_parser().parse_args(
        [
            "evaluate-transformer",
            "--csv",
            "test.csv",
            "--model",
            "transformer_model",
        ]
    )

    assert args.command == "evaluate-transformer"
    assert args.batch_size == 8
    assert args.max_length is None


def test_evaluate_transformer_cli_custom_options() -> None:
    """Verify that evaluation arguments can be overridden."""
    args = build_parser().parse_args(
        [
            "evaluate-transformer",
            "--csv",
            "test.csv",
            "--model",
            "transformer_model",
            "--batch-size",
            "4",
            "--max-length",
            "64",
        ]
    )

    assert args.command == "evaluate-transformer"
    assert args.batch_size == 4
    assert args.max_length == 64


def test_train_transformer_cli_execution(tmp_path, monkeypatch) -> None:
    """Verify transformer training and saving through the CLI."""
    csv_path = tmp_path / "train.csv"
    model_path = tmp_path / "transformer_model"

    texts = ["no cap", "lowkey fire", "thank you", "great video"]
    labels = [1, 1, 0, 0]

    pd.DataFrame(
        {
            "text": texts,
            "label": labels,
        }
    ).to_csv(csv_path, index=False)

    model = Mock()
    tokenizer = Mock()

    mock_train = Mock(return_value=(model, tokenizer, [0.7, 0.5]))
    mock_save = Mock()

    monkeypatch.setattr(
        "genz_slang.transformer.train_transformer",
        mock_train,
    )
    monkeypatch.setattr(
        "genz_slang.transformer.save_transformer",
        mock_save,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "genz-slang",
            "train-transformer",
            "--csv",
            str(csv_path),
            "--output",
            str(model_path),
            "--model-name",
            "vinai/bertweet-base",
            "--max-length",
            "64",
            "--learning-rate",
            "0.00003",
            "--batch-size",
            "4",
            "--epochs",
            "2",
            "--weight-decay",
            "0.02",
            "--seed",
            "123",
            "--class-weights",
        ],
    )

    main()

    expected_config = TransformerConfig(
        model_name="vinai/bertweet-base",
        max_length=64,
        learning_rate=3e-5,
        batch_size=4,
        epochs=2,
        weight_decay=0.02,
        seed=123,
        use_class_weights=True,
    )

    mock_train.assert_called_once_with(
        texts,
        labels,
        expected_config,
    )

    mock_save.assert_called_once_with(
        model,
        tokenizer,
        model_path,
    )


@pytest.mark.parametrize(
    "saved_length, override_length, expected_length",
    [
        (64, None, 64),
        (64, 32, 32),
        (None, None, DEFAULT_MAX_LENGTH),
    ],
)
def test_evaluate_transformer_cli_execution(
    tmp_path,
    monkeypatch,
    capsys,
    saved_length,
    override_length,
    expected_length,
) -> None:
    """Verify transformer evaluation and maximum length selection."""
    csv_path = tmp_path / "test.csv"
    model_path = tmp_path / "transformer_model"

    texts = ["no cap", "thank you"]
    labels = [1, 0]

    pd.DataFrame(
        {
            "text": texts,
            "label": labels,
        }
    ).to_csv(csv_path, index=False)

    model = Mock()
    model.config = SimpleNamespace()

    if saved_length is not None:
        model.config.training_max_length = saved_length

    tokenizer = Mock()

    expected_metrics = {
        "accuracy": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "macro_f1": 1.0,
        "weighted_f1": 1.0,
        "confusion_matrix": [[1, 0], [0, 1]],
        "classification_report": {},
    }

    mock_load = Mock(return_value=(model, tokenizer))
    mock_evaluate = Mock(return_value=expected_metrics)

    monkeypatch.setattr(
        "genz_slang.transformer.load_transformer",
        mock_load,
    )
    monkeypatch.setattr(
        "genz_slang.transformer.evaluate_transformer",
        mock_evaluate,
    )

    cli_args = [
        "genz-slang",
        "evaluate-transformer",
        "--csv",
        str(csv_path),
        "--model",
        str(model_path),
        "--batch-size",
        "4",
    ]

    if override_length is not None:
        cli_args.extend(["--max-length", str(override_length)])

    monkeypatch.setattr(sys, "argv", cli_args)

    main()

    mock_load.assert_called_once_with(model_path)

    mock_evaluate.assert_called_once_with(
        texts,
        labels,
        model,
        tokenizer,
        max_length=expected_length,
        batch_size=4,
    )

    scores = json.loads(capsys.readouterr().out)

    assert scores == expected_metrics


def test_tune_nb_cli(tmp_path, monkeypatch, capsys) -> None:
    """Report the best settings as train-nb options, grouping folds by video."""
    csv_path = tmp_path / "train.csv"
    pd.DataFrame(
        {
            "text": ["no cap bro", "lowkey fire", "thank you", "great recipe"] * 5,
            "label": [1, 1, 0, 0] * 5,
            "video_id": [f"v{i // 4}" for i in range(20)],
        }
    ).to_csv(csv_path, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["genz-slang", "tune-nb", "--csv", str(csv_path), "--alphas", "0.1", "0.5"],
    )

    main()
    output = json.loads(capsys.readouterr().out)

    assert len(output["all"]) == 2 * 3 * 2
    assert output["best"] == output["all"][0]
    assert output["train_nb_options"].startswith("--alpha ")


def test_evaluate_nb_cli_saves_predictions(tmp_path, monkeypatch) -> None:
    """Write per-sentence predictions when --predictions is given."""
    train_path = tmp_path / "train.csv"
    model_path = tmp_path / "model.joblib"
    predictions_path = tmp_path / "predictions.csv"
    pd.DataFrame({"text": ["no cap", "slay", "thank you", "hello"], "label": [1, 1, 0, 0]}).to_csv(
        train_path, index=False
    )
    for args in [
        ["train-nb", "--csv", str(train_path), "--output", str(model_path)],
        [
            "evaluate-nb",
            "--csv",
            str(train_path),
            "--model",
            str(model_path),
            "--predictions",
            str(predictions_path),
        ],
    ]:
        monkeypatch.setattr(sys, "argv", ["genz-slang", *args])
        main()

    assert list(pd.read_csv(predictions_path).columns) == ["text", "label", "prediction", "correct"]


def test_log_file_option(tmp_path, monkeypatch) -> None:
    """Write log messages to the file given with --log-file."""
    train_path = tmp_path / "train.csv"
    log_path = tmp_path / "logs" / "run.log"
    pd.DataFrame({"text": ["no cap", "slay", "thank you", "hello"], "label": [1, 1, 0, 0]}).to_csv(
        train_path, index=False
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "genz-slang",
            "--log-file",
            str(log_path),
            "train-nb",
            "--csv",
            str(train_path),
            "--output",
            str(tmp_path / "model.joblib"),
        ],
    )

    main()

    log_text = log_path.read_text(encoding="utf-8")
    assert "Saved Naive Bayes model" in log_text
    assert "Strongest slang signals" in log_text
