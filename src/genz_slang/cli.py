"""Command-line entry points for reproducible project experiments."""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from genz_slang.baseline import KeywordBaseline, load_lexicon
from genz_slang.data_prep import prepare_data
from genz_slang.evaluation import (
    comprehensive_metrics,
    load_labeled_csv,
    majority_class_baseline,
    save_predictions,
)
from genz_slang.naive_bayes import (
    DEFAULT_ALPHAS,
    NGRAM_OPTIONS,
    load_model,
    save_model,
    top_slang_features,
    train_naive_bayes,
    tune_naive_bayes,
)

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Define supported CLI commands and required arguments."""
    parser = argparse.ArgumentParser(prog="genz-slang", description="Gen-Z slang NLP project")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument("--log-file", type=Path, help="Also write log messages to this file")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Display implementation status")
    prep = sub.add_parser(
        "prepare-data", help="Clean Master_file.xlsx and split it into train/test CSVs by video"
    )
    prep.add_argument("--xlsx", type=Path, required=True)
    prep.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    prep.add_argument("--seed", type=int, default=42)
    tune = sub.add_parser(
        "tune-nb", help="Compare Naive Bayes settings by cross-validation on a TRAINING CSV"
    )
    tune.add_argument("--csv", type=Path, required=True)
    tune.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    tune.add_argument(
        "--group-column",
        default="video_id",
        help="Keep rows sharing this column in the same fold; 'none' to disable",
    )
    tune.add_argument("--seed", type=int, default=42)
    pred = sub.add_parser("predict-baseline", help="Predict with the slang dictionary")
    pred.add_argument("--text", required=True)
    pred.add_argument("--lexicon", type=Path, required=True)
    evb = sub.add_parser("evaluate-baseline", help="Evaluate baseline on a labeled CSV")
    evb.add_argument("--csv", type=Path, required=True)
    evb.add_argument("--lexicon", type=Path, required=True)
    evb.add_argument("--predictions", type=Path, help="Optional CSV of per-sentence predictions")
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
    evn.add_argument("--predictions", type=Path, help="Optional CSV of per-sentence predictions")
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


def configure_logging(verbose: bool = False, log_file: Path | None = None) -> None:
    """Send log messages to the terminal and, optionally, to a log file."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def main() -> None:
    """Parse arguments, run an implemented experiment, and print machine-readable output."""
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(verbose=args.verbose, log_file=args.log_file)

    if args.command == "status":
        print("Implemented: keyword baseline, majority baseline, Naive Bayes, transformer.")
        print("Available: data preparation, evaluation metrics, and CLI experiments.")
        print("See the README for the full workflow to reproduce the reported results.")

    elif args.command == "prepare-data":
        counts = prepare_data(args.xlsx, args.output_dir, seed=args.seed)
        if counts["needs_label"]:
            LOGGER.warning(
                "%d rows have no usable label; see %s",
                counts["needs_label"],
                args.output_dir / "needs_label.csv",
            )
        print(json.dumps(counts, indent=2))

    elif args.command == "tune-nb":
        texts, labels = load_labeled_csv(str(args.csv))
        groups = None
        if args.group_column.lower() != "none":
            frame = pd.read_csv(args.csv)
            if args.group_column in frame.columns:
                groups = frame[args.group_column].astype(str).tolist()
            else:
                LOGGER.warning("No %r column; folds will not be grouped", args.group_column)
        results = tune_naive_bayes(
            texts, labels, groups=groups, alphas=tuple(args.alphas), seed=args.seed
        )
        for r in results:
            prior = "uniform" if r["uniform_prior"] else "learned"
            LOGGER.info(
                "alpha=%-5s ngrams=%-7s prior=%-7s F1=%.3f (+/- %.3f)",
                r["alpha"],
                r["ngram_range"],
                prior,
                r["mean_f1"],
                r["std_f1"],
            )
        best = results[0]
        options = f"--alpha {best['alpha']} --ngram-range {best['ngram_range']}"
        if best["uniform_prior"]:
            options += " --uniform-prior"
        print(json.dumps({"best": best, "train_nb_options": options, "all": results}, indent=2))

    elif args.command == "predict-baseline":
        model = KeywordBaseline(load_lexicon(args.lexicon))
        print(json.dumps({"prediction": model.predict_one(args.text)}))

    elif args.command == "evaluate-baseline":
        texts, labels = load_labeled_csv(str(args.csv))
        model = KeywordBaseline(load_lexicon(args.lexicon))
        predictions = model.predict(texts)
        if args.predictions:
            save_predictions(texts, labels, predictions, args.predictions)
        print(json.dumps(comprehensive_metrics(labels, predictions), indent=2))

    elif args.command == "train-nb":
        texts, labels = load_labeled_csv(str(args.csv))

        model = train_naive_bayes(
            texts,
            labels,
            alpha=args.alpha,
            ngram_range=NGRAM_OPTIONS[args.ngram_range],
            fit_prior=not args.uniform_prior,
        )

        save_model(model, args.output)
        LOGGER.info("Strongest slang signals: %s", ", ".join(top_slang_features(model)))

    elif args.command == "evaluate-nb":
        texts, labels = load_labeled_csv(str(args.csv))
        model = load_model(args.model)
        predictions = model.predict(texts).tolist()
        if args.predictions:
            save_predictions(texts, labels, predictions, args.predictions)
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
