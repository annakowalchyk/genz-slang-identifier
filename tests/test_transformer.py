"""Unit tests for transformer-based slang classification."""

import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from genz_slang.transformer import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_NAME,
    TransformerConfig,
    compute_class_weights,
    evaluate_transformer,
    get_device,
    load_tokenizer,
    load_transformer,
    load_transformer_model,
    predict_transformer,
    save_transformer,
    tokenize_texts,
    train_transformer,
)


def test_transformer_config_defaults():
    """Verify the default transformer hyperparameters."""
    config = TransformerConfig()

    assert config.model_name == DEFAULT_MODEL_NAME
    assert config.max_length == DEFAULT_MAX_LENGTH
    assert config.learning_rate == 2e-5
    assert config.batch_size == 8
    assert config.epochs == 3
    assert config.weight_decay == 0.01
    assert config.seed == 42
    assert config.use_class_weights is False


def test_transformer_config_custom_values():
    """Verify that default hyperparameters can be overridden."""
    config = TransformerConfig(
        model_name="vinai/bertweet-base",
        max_length=64,
        learning_rate=3e-5,
        batch_size=16,
        epochs=5,
        weight_decay=0.02,
        seed=123,
        use_class_weights=True,
    )

    assert config.model_name == "vinai/bertweet-base"
    assert config.max_length == 64
    assert config.learning_rate == 3e-5
    assert config.batch_size == 16
    assert config.epochs == 5
    assert config.weight_decay == 0.02
    assert config.seed == 123
    assert config.use_class_weights is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_name": ""},
        {"max_length": 0},
        {"learning_rate": -0.01},
        {"learning_rate": float("inf")},
        {"learning_rate": float("nan")},
        {"batch_size": 0},
        {"epochs": 0},
        {"weight_decay": -0.01},
        {"weight_decay": float("inf")},
        {"seed": -1},
        {"use_class_weights": "yes"},
    ],
)
def test_transformer_config_invalid_values(kwargs):
    """Verify that invalid hyperparameters raise an error."""
    with pytest.raises(ValueError):
        TransformerConfig(**kwargs)


def test_load_bertweet_tokenizer():
    """Verify that BERTweet uses its required tokenizer settings."""
    pytest.importorskip("transformers")

    with patch("transformers.AutoTokenizer.from_pretrained") as mock_load:
        tokenizer = load_tokenizer()

        mock_load.assert_called_once_with(
            DEFAULT_MODEL_NAME,
            use_fast=False,
            normalization=True,
        )

        assert tokenizer is mock_load.return_value


def test_load_alternative_tokenizer():
    """Verify support for alternative pretrained models."""
    pytest.importorskip("transformers")

    with patch("transformers.AutoTokenizer.from_pretrained") as mock_load:
        tokenizer = load_tokenizer("roberta-base")

        mock_load.assert_called_once_with("roberta-base")

        assert tokenizer is mock_load.return_value


def test_tokenize_texts():
    """Verify that texts are passed to the tokenizer correctly."""
    tokenizer = Mock()

    texts = [
        "29:55 she ate u tf up😭😭",
        "Thank you for the video",
    ]

    result = tokenize_texts(
        texts,
        tokenizer,
        max_length=64,
    )

    tokenizer.assert_called_once_with(
        texts,
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )

    assert result is tokenizer.return_value


@pytest.mark.parametrize(
    "texts",
    [
        [],
        [""],
        ["   "],
        [None],
        [123],
    ],
)
def test_tokenize_texts_invalid_input(texts):
    """Verify that invalid texts are rejected."""
    tokenizer = Mock()

    with pytest.raises(ValueError):
        tokenize_texts(texts, tokenizer)

    tokenizer.assert_not_called()


def test_tokenize_texts_invalid_max_length():
    """Verify that maximum sequence length must be positive."""
    tokenizer = Mock()

    with pytest.raises(ValueError):
        tokenize_texts(["no cap"], tokenizer, max_length=0)

    tokenizer.assert_not_called()


def test_get_device_cuda():
    """Verify that CUDA is prioritized when available."""
    pytest.importorskip("torch")

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.backends.mps.is_available", return_value=True),
    ):
        assert get_device().type == "cuda"


def test_get_device_mps():
    """Verify that MPS is selected when CUDA is unavailable."""
    pytest.importorskip("torch")

    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.backends.mps.is_available", return_value=True),
    ):
        assert get_device().type == "mps"


def test_get_device_cpu():
    """Verify that CPU is selected when GPUs are unavailable."""
    pytest.importorskip("torch")

    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.backends.mps.is_available", return_value=False),
    ):
        assert get_device().type == "cpu"


def test_load_transformer_model():
    """Verify that BERTweet is configured for binary classification."""
    pytest.importorskip("transformers")

    with patch("transformers.AutoModelForSequenceClassification.from_pretrained") as mock_load:
        model = load_transformer_model()

        mock_load.assert_called_once_with(
            DEFAULT_MODEL_NAME,
            num_labels=2,
            id2label={0: "Non-slang", 1: "Gen Z slang"},
            label2id={"Non-slang": 0, "Gen Z slang": 1},
        )

        assert model is mock_load.return_value


def test_load_alternative_transformer_model():
    """Verify that alternative pretrained models are supported."""
    pytest.importorskip("transformers")

    with patch("transformers.AutoModelForSequenceClassification.from_pretrained") as mock_load:
        model = load_transformer_model("roberta-base")

        mock_load.assert_called_once_with(
            "roberta-base",
            num_labels=2,
            id2label={0: "Non-slang", 1: "Gen Z slang"},
            label2id={"Non-slang": 0, "Gen Z slang": 1},
        )

        assert model is mock_load.return_value


def test_compute_class_weights_balanced():
    """Verify equal weights for balanced classes."""
    pytest.importorskip("torch")

    weights = compute_class_weights([0, 0, 1, 1])

    assert weights.tolist() == pytest.approx([1.0, 1.0])


def test_compute_class_weights_imbalanced():
    """Verify larger weights for the minority slang class."""
    pytest.importorskip("torch")

    labels = [0] * 90 + [1] * 10
    weights = compute_class_weights(labels)

    assert weights.tolist() == pytest.approx([100 / 180, 5.0])
    assert weights[1] > weights[0]


def test_compute_class_weights_reverse_imbalance():
    """Verify weighting when non-slang is the minority class."""
    pytest.importorskip("torch")

    labels = [0] * 10 + [1] * 90
    weights = compute_class_weights(labels)

    assert weights.tolist() == pytest.approx([5.0, 100 / 180])
    assert weights[0] > weights[1]


def test_compute_class_weights_empty_labels():
    """Verify that empty labels are rejected."""
    pytest.importorskip("torch")

    with pytest.raises(ValueError, match="Labels must not be empty"):
        compute_class_weights([])


def test_compute_class_weights_single_class():
    """Verify that both binary classes are required."""
    pytest.importorskip("torch")

    with pytest.raises(ValueError, match="requires both binary classes"):
        compute_class_weights([0, 0, 0])


def test_compute_class_weights_invalid_labels():
    """Verify that nonbinary labels are rejected."""
    pytest.importorskip("torch")

    with pytest.raises(ValueError, match="requires both binary classes"):
        compute_class_weights([0, 1, 2])


@pytest.mark.parametrize("use_class_weights", [False, True])
def test_train_transformer(use_class_weights):
    """Verify that weighted and unweighted training complete successfully."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    class TinyModel(torch.nn.Module):
        """Lightweight substitute for a pretrained transformer."""

        def __init__(self):
            """Create a single linear layer as the classifier."""
            super().__init__()
            self.config = SimpleNamespace()
            self.classifier = torch.nn.Linear(3, 2)

        def forward(self, input_ids, attention_mask):
            """Return logits computed from the masked input IDs."""
            features = input_ids.float() * attention_mask.float()
            return SimpleNamespace(logits=self.classifier(features))

    model = TinyModel()
    tokenizer = Mock()

    tokenizer.return_value = {
        "input_ids": torch.tensor(
            [
                [1, 2, 3],
                [2, 3, 4],
                [4, 5, 6],
                [5, 6, 7],
            ]
        ),
        "attention_mask": torch.ones((4, 3), dtype=torch.long),
    }

    original_weights = model.classifier.weight.detach().clone()

    config = TransformerConfig(
        epochs=2,
        batch_size=2,
        max_length=64,
        use_class_weights=use_class_weights,
    )

    texts = [
        "no cap",
        "thank you",
        "great video",
        "beautiful weather",
    ]
    labels = [1, 0, 0, 0]

    with (
        patch(
            "genz_slang.transformer.get_device",
            return_value=torch.device("cpu"),
        ),
        patch(
            "genz_slang.transformer.load_tokenizer",
            return_value=tokenizer,
        ),
        patch(
            "genz_slang.transformer.load_transformer_model",
            return_value=model,
        ),
        patch(
            "genz_slang.transformer.compute_class_weights",
            wraps=compute_class_weights,
        ) as mock_weights,
    ):
        trained_model, trained_tokenizer, losses = train_transformer(
            texts,
            labels,
            config,
        )

    assert trained_model is model
    assert trained_tokenizer is tokenizer
    assert len(losses) == 2
    assert all(math.isfinite(loss) for loss in losses)
    assert all(loss >= 0 for loss in losses)
    assert not torch.equal(original_weights, model.classifier.weight)
    assert model.training is False
    assert model.config.training_max_length == 64
    assert model.config.training_model_name == DEFAULT_MODEL_NAME

    if use_class_weights:
        mock_weights.assert_called_once_with(labels)
    else:
        mock_weights.assert_not_called()


@pytest.mark.parametrize(
    "texts, labels",
    [
        ([], []),
        (["no cap"], [1, 0]),
        (["", "thank you"], [1, 0]),
        (["   ", "thank you"], [1, 0]),
        ([None, "thank you"], [1, 0]),
        (["no cap", "lowkey fire"], [1, 1]),
        (["no cap", "thank you"], [1, 2]),
    ],
)
def test_train_transformer_invalid_input(texts, labels):
    """Verify that invalid training inputs are rejected."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    with patch("genz_slang.transformer.load_transformer_model") as mock_load:
        with pytest.raises(ValueError):
            train_transformer(texts, labels)

        mock_load.assert_not_called()


def test_predict_transformer():
    """Verify binary predictions, batching, and prediction order."""
    torch = pytest.importorskip("torch")

    model = Mock()
    model.parameters.return_value = iter([torch.nn.Parameter(torch.zeros(1))])

    model.side_effect = [
        SimpleNamespace(
            logits=torch.tensor(
                [
                    [0.1, 0.9],
                    [0.8, 0.2],
                ]
            )
        ),
        SimpleNamespace(
            logits=torch.tensor(
                [
                    [0.2, 0.8],
                ]
            )
        ),
    ]

    tokenizer = Mock()
    tokenizer.side_effect = [
        {
            "input_ids": torch.ones((2, 3), dtype=torch.long),
            "attention_mask": torch.ones((2, 3), dtype=torch.long),
        },
        {
            "input_ids": torch.ones((1, 3), dtype=torch.long),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
        },
    ]

    texts = [
        "29:55 she ate u tf up😭😭",
        "Thank you for the video",
        "lowkey fire",
    ]

    predictions = predict_transformer(
        texts,
        model,
        tokenizer,
        max_length=64,
        batch_size=2,
    )

    assert predictions == [1, 0, 1]
    assert len(predictions) == len(texts)
    assert all(label in {0, 1} for label in predictions)
    assert tokenizer.call_count == 2
    assert model.call_count == 2

    assert tokenizer.call_args_list[0].args[0] == texts[:2]
    assert tokenizer.call_args_list[1].args[0] == texts[2:]

    for call in tokenizer.call_args_list:
        assert call.kwargs["max_length"] == 64

    model.eval.assert_called_once()


@pytest.mark.parametrize(
    "texts",
    [
        [],
        [""],
        ["   "],
        [None],
        [123],
    ],
)
def test_predict_transformer_invalid_texts(texts):
    """Verify that invalid prediction inputs are rejected."""
    pytest.importorskip("torch")

    model = Mock()
    tokenizer = Mock()

    with pytest.raises(ValueError):
        predict_transformer(texts, model, tokenizer)

    tokenizer.assert_not_called()
    model.assert_not_called()


@pytest.mark.parametrize("max_length", [0, -1])
def test_predict_transformer_invalid_max_length(max_length):
    """Verify that maximum sequence length must be positive."""
    pytest.importorskip("torch")

    with pytest.raises(ValueError):
        predict_transformer(
            ["no cap"],
            Mock(),
            Mock(),
            max_length=max_length,
        )


@pytest.mark.parametrize("batch_size", [0, -1])
def test_predict_transformer_invalid_batch_size(batch_size):
    """Verify that batch size must be positive."""
    pytest.importorskip("torch")

    with pytest.raises(ValueError):
        predict_transformer(
            ["no cap"],
            Mock(),
            Mock(),
            batch_size=batch_size,
        )


def test_save_transformer(tmp_path):
    """Verify that the model and tokenizer are saved correctly."""
    model = Mock()
    tokenizer = Mock()

    output_path = tmp_path / "saved_model"

    save_transformer(model, tokenizer, output_path)

    assert output_path.is_dir()

    model.save_pretrained.assert_called_once_with(output_path)
    tokenizer.save_pretrained.assert_called_once_with(output_path)


def test_save_transformer_existing_directory(tmp_path):
    """Verify that saving works when the directory already exists."""
    model = Mock()
    tokenizer = Mock()

    output_path = tmp_path / "saved_model"
    output_path.mkdir()

    save_transformer(model, tokenizer, output_path)

    assert output_path.is_dir()

    model.save_pretrained.assert_called_once_with(output_path)
    tokenizer.save_pretrained.assert_called_once_with(output_path)


def test_save_transformer_string_path(tmp_path):
    """Verify that string paths are supported."""
    model = Mock()
    tokenizer = Mock()

    output_path = tmp_path / "saved_model"

    save_transformer(model, tokenizer, str(output_path))

    assert output_path.is_dir()

    model.save_pretrained.assert_called_once_with(output_path)
    tokenizer.save_pretrained.assert_called_once_with(output_path)


def test_load_transformer(tmp_path):
    """Verify that saved models and tokenizers are loaded locally."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    model_path = tmp_path / "saved_model"
    model_path.mkdir()

    device = torch.device("cpu")

    with (
        patch("transformers.AutoModelForSequenceClassification.from_pretrained") as mock_model,
        patch("transformers.AutoTokenizer.from_pretrained") as mock_tokenizer,
        patch(
            "genz_slang.transformer.get_device",
            return_value=device,
        ),
    ):
        model, tokenizer = load_transformer(model_path)

    mock_model.assert_called_once_with(
        model_path,
        local_files_only=True,
    )

    mock_tokenizer.assert_called_once_with(
        model_path,
        use_fast=False,
        normalization=True,
        local_files_only=True,
    )

    assert model is mock_model.return_value
    assert tokenizer is mock_tokenizer.return_value

    model.to.assert_called_once_with(device)
    model.eval.assert_called_once()


def test_load_transformer_missing_directory(tmp_path):
    """Verify that nonexistent model directories raise an error."""
    pytest.importorskip("transformers")

    missing_path = tmp_path / "nonexistent_model"

    with pytest.raises(
        FileNotFoundError,
        match="Transformer model directory not found",
    ):
        load_transformer(missing_path)


def test_evaluate_transformer():
    """Verify that transformer predictions produce correct metrics."""
    model = Mock()
    tokenizer = Mock()

    texts = [
        "no cap",
        "thank you for the video",
        "lowkey fire",
        "great explanation",
    ]

    labels = [1, 0, 1, 0]
    predictions = [1, 0, 0, 0]

    with patch(
        "genz_slang.transformer.predict_transformer",
        return_value=predictions,
    ) as mock_predict:
        metrics = evaluate_transformer(
            texts,
            labels,
            model,
            tokenizer,
            max_length=64,
            batch_size=2,
        )

    mock_predict.assert_called_once_with(
        texts,
        model,
        tokenizer,
        max_length=64,
        batch_size=2,
    )

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(2 / 3)


def test_evaluate_transformer_perfect_predictions():
    """Verify metrics when all predictions are correct."""
    texts = ["no cap", "thank you"]
    labels = [1, 0]

    with patch(
        "genz_slang.transformer.predict_transformer",
        return_value=[1, 0],
    ):
        metrics = evaluate_transformer(
            texts,
            labels,
            Mock(),
            Mock(),
        )

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)


def test_evaluate_transformer_majority_predictions():
    """Verify metrics when no slang comments are predicted."""
    texts = [
        "no cap",
        "thank you",
        "lowkey fire",
        "great video",
    ]
    labels = [1, 0, 1, 0]

    with patch(
        "genz_slang.transformer.predict_transformer",
        return_value=[0, 0, 0, 0],
    ):
        metrics = evaluate_transformer(
            texts,
            labels,
            Mock(),
            Mock(),
        )

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.0)
    assert metrics["recall"] == pytest.approx(0.0)
    assert metrics["f1"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "texts, labels",
    [
        ([], []),
        (["no cap"], []),
        (["no cap"], [1, 0]),
        (["no cap", "thank you"], [1, 2]),
        (["no cap", "thank you"], [1, -1]),
    ],
)
def test_evaluate_transformer_invalid_input(texts, labels):
    """Verify that invalid evaluation inputs are rejected."""
    with patch("genz_slang.transformer.predict_transformer") as mock_predict:
        with pytest.raises(ValueError):
            evaluate_transformer(
                texts,
                labels,
                Mock(),
                Mock(),
            )

        mock_predict.assert_not_called()
