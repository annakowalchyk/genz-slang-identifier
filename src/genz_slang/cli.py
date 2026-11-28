"""Command-line entry points for reproducible project experiments."""

import argparse
import json
import logging
from pathlib import Path

from genz_slang.baseline import KeywordBaseline, load_lexicon
from genz_slang.evaluation import (
    comprehensive_metrics,
    load_labeled_csv,
    majority_class_baseline,
)
from genz_slang.naive_bayes import load_model, save_model, train_naive_bayes

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Define supported CLI commands and required arguments."""
    parser = argparse.ArgumentParser(prog="genz-slang", description="Gen-Z slang NLP project")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Display starter implementation status")
    pred = sub.add_parser("predict-baseline", help="Predict with the slang dictionary")
    pred.add_argument("--text", required=True)
    pred.add_argument("--lexicon", type=Path, required=True)
    evb = sub.add_parser("evaluate-baseline", help="Evaluate baseline on a labeled CSV")
    evb.add_argument("--csv", type=Path, required=True)
    evb.add_argument("--lexicon", type=Path, required=True)
    train = sub.add_parser("train-nb", help="Train Naive Bayes on a TRAINING CSV")
    train.add_argument("--csv", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--alpha", type=float, default=0.5)
    train.add_argument(
        "--ngram-range",
        choices=["unigram", "bigram", "both"],
        default="unigram",
        help="Select unigram, bigram, or combined features",
    )
    train.add_argument(
        "--uniform-prior",
        action="store_true",
        help="Use equal class priors instead of learned class frequencies",
    )
    evn = sub.add_parser("evaluate-nb", help="Evaluate a trusted saved model on a TEST CSV")
    evn.add_argument("--csv", type=Path, required=True)
    evn.add_argument("--model", type=Path, required=True)
    evm = sub.add_parser("evaluate-majority", help="Evaluate the majority-class baseline")
    evm.add_argument("--train-csv", type=Path, required=True)
    evm.add_argument("--test-csv", type=Path, required=True)

    train_tf = sub.add_parser(
        "train-transformer",
        help="Fine-tune a transformer on a TRAINING CSV",
    )
    train_tf.add_argument("--csv", type=Path, required=True)
    train_tf.add_argument("--output", type=Path, required=True)
    train_tf.add_argument("--model-name", default="vinai/bertweet-base")
    train_tf.add_argument("--max-length", type=int, default=128)
    train_tf.add_argument("--learning-rate", type=float, default=2e-5)
    train_tf.add_argument("--batch-size", type=int, default=8)
    train_tf.add_argument("--epochs", type=int, default=3)
    train_tf.add_argument("--weight-decay", type=float, default=0.01)
    train_tf.add_argument("--seed", type=int, default=42)
    train_tf.add_argument(
        "--class-weights",
        action="store_true",
        help="Use balanced class weights during training",
    )

    evt = sub.add_parser(
        "evaluate-transformer",
        help="Evaluate a saved transformer on a TEST CSV",
    )
    evt.add_argument("--csv", type=Path, required=True)
    evt.add_argument("--model", type=Path, required=True)
    evt.add_argument("--batch-size", type=int, default=8)
    evt.add_argument("--max-length", type=int, default=None)

    return parser


def main() -> None:
    """Parse arguments, run an implemented experiment, and print machine-readable output."""
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    if args.command == "status":
        print("Implemented: keyword baseline, majority baseline, Naive Bayes, transformer.")
        print("Available: preprocessing, evaluation metrics, and CLI experiments.")
        print("Pending: finalized labeled dataset and final model experiments.")

    elif args.command == "predict-baseline":
        model = KeywordBaseline(load_lexicon(args.lexicon))
        print(json.dumps({"prediction": model.predict_one(args.text)}))

    elif args.command == "evaluate-baseline":
        texts, labels = load_labeled_csv(str(args.csv))
        model = KeywordBaseline(load_lexicon(args.lexicon))
        predictions = model.predict(texts)
        print(json.dumps(comprehensive_metrics(labels, predictions), indent=2))

    elif args.command == "train-nb":
        texts, labels = load_labeled_csv(str(args.csv))

        ngram_options = {
            "unigram": (1, 1),
            "bigram": (2, 2),
            "both": (1, 2),
        }

        model = train_naive_bayes(
            texts,
            labels,
            alpha=args.alpha,
            ngram_range=ngram_options[args.ngram_range],
            fit_prior=not args.uniform_prior,
        )

        save_model(model, args.output)
        LOGGER.info("Saved trained model to %s", args.output)

    elif args.command == "evaluate-nb":
        texts, labels = load_labeled_csv(str(args.csv))
        model = load_model(args.model)
        predictions = model.predict(texts).tolist()
        print(json.dumps(comprehensive_metrics(labels, predictions), indent=2))

    elif args.command == "evaluate-majority":
        _, train_labels = load_labeled_csv(str(args.train_csv))
        _, test_labels = load_labeled_csv(str(args.test_csv))
        print(
            json.dumps(
                majority_class_baseline(train_labels, test_labels),
                indent=2,
            )
        )
    elif args.command == "train-transformer":
        from genz_slang.transformer import (
            TransformerConfig,
            save_transformer,
            train_transformer,
        )

        texts, labels = load_labeled_csv(str(args.csv))

        config = TransformerConfig(
            model_name=args.model_name,
            max_length=args.max_length,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            epochs=args.epochs,
            weight_decay=args.weight_decay,
            seed=args.seed,
            use_class_weights=args.class_weights,
        )

        model, tokenizer, training_losses = train_transformer(
            texts,
            labels,
            config,
        )

        save_transformer(model, tokenizer, args.output)

        LOGGER.info("Saved trained transformer to %s", args.output)
        LOGGER.info("Training losses: %s", training_losses)

    elif args.command == "evaluate-transformer":
        from genz_slang.transformer import (
            DEFAULT_MAX_LENGTH,
            evaluate_transformer,
            load_transformer,
        )

        texts, labels = load_labeled_csv(str(args.csv))

        model, tokenizer = load_transformer(args.model)

        max_length = args.max_length

        if max_length is None:
            max_length = getattr(
                model.config,
                "training_max_length",
                DEFAULT_MAX_LENGTH,
            )

        metrics = evaluate_transformer(
            texts,
            labels,
            model,
            tokenizer,
            max_length=max_length,
            batch_size=args.batch_size,
        )

        print(json.dumps(metrics, indent=2))
