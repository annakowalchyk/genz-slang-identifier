"""Transformer-based binary classification for Gen Z slang."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_NAME = "vinai/bertweet-base"
DEFAULT_MAX_LENGTH = 128
LOGGER = logging.getLogger(__name__)


@dataclass
class TransformerConfig:
    """Configurable hyperparameters for transformer training."""

    model_name: str = DEFAULT_MODEL_NAME
    max_length: int = DEFAULT_MAX_LENGTH
    learning_rate: float = 2e-5
    batch_size: int = 8
    epochs: int = 3
    weight_decay: float = 0.01
    seed: int = 42
    use_class_weights: bool = False

    def __post_init__(self) -> None:
        """Validate training hyperparameters."""
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a nonempty string")

        if self.max_length <= 0:
            raise ValueError("max_length must be positive")

        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if self.epochs <= 0:
            raise ValueError("epochs must be positive")

        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")

        if self.seed < 0:
            raise ValueError("seed must be nonnegative")

        if not isinstance(self.use_class_weights, bool):
            raise ValueError("use_class_weights must be a boolean")


def load_tokenizer(model_name: str = DEFAULT_MODEL_NAME):
    """Load the pretrained tokenizer associated with the transformer."""
    from transformers import AutoTokenizer

    if model_name.lower().startswith("vinai/bertweet"):
        return AutoTokenizer.from_pretrained(
            model_name,
            use_fast=False,
            normalization=True,
        )

    return AutoTokenizer.from_pretrained(model_name)


def tokenize_texts(
    texts: list[str],
    tokenizer,
    max_length: int = DEFAULT_MAX_LENGTH,
):
    """Convert input texts into transformer-compatible tensors."""
    if not texts:
        raise ValueError("Tokenization requires at least one text")

    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Input texts must be nonempty strings")

    if max_length <= 0:
        raise ValueError("max_length must be positive")

    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def get_device():
    """Select the best available device for transformer training."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_transformer_model(model_name: str = DEFAULT_MODEL_NAME):
    """Load a pretrained transformer for binary slang classification."""
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "Non-slang", 1: "Gen Z slang"},
        label2id={"Non-slang": 0, "Gen Z slang": 1},
    )


def compute_class_weights(labels: list[int]):
    """Calculate balanced class weights from training labels."""
    import torch

    if not labels:
        raise ValueError("Labels must not be empty")

    if set(labels) != {0, 1}:
        raise ValueError("Class weighting requires both binary classes")

    total = len(labels)
    count_0 = labels.count(0)
    count_1 = labels.count(1)

    weights = [
        total / (2 * count_0),
        total / (2 * count_1),
    ]

    return torch.tensor(weights, dtype=torch.float32)


def train_transformer(
    texts: list[str],
    labels: list[int],
    config: TransformerConfig | None = None,
):
    """Fine-tune a pretrained transformer for binary slang classification."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import set_seed

    if config is None:
        config = TransformerConfig()

    if not texts or len(texts) != len(labels):
        raise ValueError("Training requires matching, nonempty texts and labels")

    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Training texts must be nonempty strings")

    if set(labels) != {0, 1}:
        raise ValueError("Training requires both binary classes")

    set_seed(config.seed)
    device = get_device()

    tokenizer = load_tokenizer(config.model_name)
    model = load_transformer_model(config.model_name)

    model.config.training_max_length = config.max_length
    model.config.training_model_name = config.model_name

    model.to(device)

    encodings = tokenize_texts(
        texts,
        tokenizer,
        max_length=config.max_length,
    )

    dataset = TensorDataset(
        encodings["input_ids"],
        encodings["attention_mask"],
        torch.tensor(labels, dtype=torch.long),
    )

    generator = torch.Generator().manual_seed(config.seed)

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    class_weights = None

    if config.use_class_weights:
        class_weights = compute_class_weights(labels).to(device)

    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)

    training_losses = []

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0

        for input_ids, attention_mask, batch_labels in dataloader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            loss = loss_function(outputs.logits, batch_labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(dataloader)
        training_losses.append(average_loss)

        LOGGER.info("Epoch %d/%d - Training loss: %.4f", epoch + 1, config.epochs, average_loss)

    model.eval()

    return model, tokenizer, training_losses


def predict_transformer(
    texts: list[str],
    model,
    tokenizer,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = 8,
) -> list[int]:
    """Predict binary slang labels for new texts."""
    import torch

    if not texts:
        raise ValueError("Prediction requires at least one text")

    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Prediction texts must be nonempty strings")

    if max_length <= 0:
        raise ValueError("max_length must be positive")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    device = next(model.parameters()).device
    model.eval()

    predictions = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]

            encodings = tokenize_texts(
                batch,
                tokenizer,
                max_length=max_length,
            )

            outputs = model(
                input_ids=encodings["input_ids"].to(device),
                attention_mask=encodings["attention_mask"].to(device),
            )

            batch_predictions = torch.argmax(
                outputs.logits,
                dim=1,
            )

            predictions.extend(batch_predictions.cpu().tolist())

    return predictions


def save_transformer(
    model,
    tokenizer,
    path: str | Path,
) -> None:
    """Save a fine-tuned transformer and its tokenizer."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def load_transformer(path: str | Path):
    """Load a previously saved transformer and tokenizer."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = Path(path)

    if not path.is_dir():
        raise FileNotFoundError(f"Transformer model directory not found: {path}")

    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        local_files_only=True,
    )

    model_name = getattr(model.config, "training_model_name", "")

    if (
        model_name.lower().startswith("vinai/bertweet")
        or model.config.tokenizer_class == "BertweetTokenizer"
    ):
        tokenizer = AutoTokenizer.from_pretrained(
            path,
            use_fast=False,
            normalization=True,
            local_files_only=True,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            path,
            local_files_only=True,
        )

    model.to(get_device())
    model.eval()

    return model, tokenizer


def evaluate_transformer(
    texts: list[str],
    labels: list[int],
    model,
    tokenizer,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = 8,
) -> dict:
    """Evaluate transformer predictions using shared classification metrics."""
    from genz_slang.evaluation import comprehensive_metrics

    if not texts or len(texts) != len(labels):
        raise ValueError("Evaluation requires matching, nonempty texts and labels")

    if not set(labels).issubset({0, 1}):
        raise ValueError("Evaluation labels must be binary")

    predictions = predict_transformer(
        texts,
        model,
        tokenizer,
        max_length=max_length,
        batch_size=batch_size,
    )

    return comprehensive_metrics(labels, predictions)
