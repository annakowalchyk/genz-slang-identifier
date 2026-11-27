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
    return parser


def main() -> None:
    """Parse arguments, run an implemented experiment, and print machine-readable output."""
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    if args.command == "status":
        print("Starter ready: baseline, Naive Bayes, evaluation, CLI, and tests. ")
        print("Pending: authorized data collection, labeling, transformer, final experiments.")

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
