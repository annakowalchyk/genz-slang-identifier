# Gen-Z Slang Identifier

**DSAN 5400 final project**  
**Team:** Laura Carbaugh, Nina Dukic, Anna Kowalchyk, Eamon Maloney

## Research question

Can a model identify whether a sentence contains Gen-Z slang? We plan to compare a dictionary-based keyword baseline, bag-of-words Naive Bayes with Lidstone smoothing, and a transformer classifier. We will report precision, recall, and F1 on the same held-out set of manually labeled sentences.

**Project status:** The package, a usable dictionary baseline, a Naive Bayes training/evaluation workflow, tests, logging, and CLI are provided as a **starter**. Data collection, annotation, the transformer experiment, analysis, and final results are **not yet complete**. No real data or experimental scores are included.

## Architecture

![Architecture diagram](docs/architecture.svg)

Editable source: [`docs/architecture.drawio`](docs/architecture.drawio), compatible with [draw.io](https://app.diagrams.net/).

## Setup

Requirements: Git, Conda (recommended), Python 3.11 or 3.12. Clone the GitHub repository after your team creates it:

```bash
git clone https://github.com/YOUR-ACCOUNT/genz-slang-identifier.git
cd genz-slang-identifier
conda env create -f environment.yml
conda activate genz-slang
python -m pip install -e .
```

Alternatively, in an activated compatible Python environment, run `python -m pip install -e '.[dev]'`.

## Data access and provenance

The proposal calls for (a) a Gen-Z slang and emoji dictionary and (b) around 1,000 manually reviewed sentences, initially from Reddit and otherwise via the YouTube API. **These datasets are not bundled.** Follow relevant API permissions, platform terms, and institutional research requirements; do not commit API keys, personally identifying details, or raw comments without authorization.

Place the reference dictionary locally in `data/raw/` as a CSV containing a `term` column. The Gen-Z Slang Dataset's `genz_slang.csv`, which names the column `keyword`, also works as is. Do not confuse the dictionary with the labeled sentence dataset.

The team labels comments in `Master_file.xlsx` (one tab per video category). Put it in `data/raw/` and run `genz-slang prepare-data` (see below) to create `data/processed/labeled_sentences.csv`, `train.csv` and `test.csv`. A labeled sentence CSV has these columns:

| column | meaning |
|---|---|
| `text` | sentence/comment text |
| `label` | `1` = Gen-Z slang present, `0` = absent |

Optional provenance columns can include `source` and a privacy-reviewed source ID. Split by source/video/user as appropriate to prevent near-duplicate leakage, and reserve a held-out test set before tuning.

Data is excluded by `.gitignore` except `.gitkeep` placeholders. Arrange a permission-compliant download or authorized cloud location before declaring the experiments reproducible; document source URLs, version/date, permissions, and any preprocessing.

## Command-line interface

After installation, run `genz-slang --help` (or `python -m genz_slang --help`).

To check package operation:

```bash
genz-slang status
```

To make a dictionary prediction, supply a **real, locally obtained** dictionary file containing a `term` column:

```bash
genz-slang predict-baseline --text "That song is lowkey amazing" --lexicon data/raw/slang_dictionary.csv
```

To evaluate dictionary matching on a CSV of manually labeled sentences:

```bash
genz-slang evaluate-baseline --csv data/processed/test.csv --lexicon data/raw/slang_dictionary.csv
```

### Naive Bayes experiment

1. **Prepare the data.** Reads the five category tabs of `Master_file.xlsx` (not COMBINED), repairs garbled characters, and sets aside rows whose label is blank or not 0/1 in `needs_label.csv`. It then holds out about 20% of comments as the test set, keeping every video entirely in train or entirely in test so the model is tested on videos it has never seen. `--seed` (default 42) fixes the split.

   ```bash
   genz-slang prepare-data --xlsx data/raw/Master_file.xlsx
   ```

2. **Choose settings on the training split only.** Compares alpha (0.01 to 1.0), n-grams (unigram, bigram, both) and learned vs. uniform priors with 5-fold cross-validation, grouping folds by `video_id`. It prints every setting's mean F1 and the best one as ready-to-use `train-nb` options. The test split is not touched.

   ```bash
   genz-slang tune-nb --csv data/processed/train.csv
   ```

3. **Train with the chosen settings, then evaluate once on the test split.** Training logs the words that most strongly signal slang. `--predictions` saves each test sentence with its prediction for error analysis.

   ```bash
   genz-slang train-nb --csv data/processed/train.csv --output artifacts/naive_bayes.joblib \
       --alpha 0.25 --ngram-range unigram --uniform-prior
   genz-slang evaluate-nb --csv data/processed/test.csv --model artifacts/naive_bayes.joblib \
       --predictions artifacts/nb_predictions.csv
   genz-slang evaluate-baseline --csv data/processed/test.csv --lexicon data/raw/genz_slang.csv \
       --predictions artifacts/baseline_predictions.csv
   genz-slang evaluate-majority --train-csv data/processed/train.csv \
       --test-csv data/processed/test.csv
   ```

   Replace the `train-nb` options with the `train_nb_options` that `tune-nb` prints if the data changes.

The CLI uses Python logging (`--verbose` enables more detail). Metrics display precision, recall, F1 and accuracy. The training command does **not** split data itself; `prepare-data` makes the split once, by video, so every model is trained and tested on the same comments.

### Interactive comment checker

A Streamlit app lets you paste a YouTube comment and see the Naive Bayes verdict and confidence, which dictionary terms it contains (highlighted, with definitions), and which words pushed the model toward slang. It needs the downloaded dictionary and the trained model from the steps above.

```bash
python -m genz_slang.download_data --prepare
genz-slang train-nb --csv data/processed/train.csv --output artifacts/naive_bayes.joblib \
    --alpha 0.25 --ngram-range unigram
python -m pip install -e '.[app]'
streamlit run src/genz_slang/app.py
```

## Testing and formatting

```bash
python -m pytest
ruff check .
ruff format --check .
```

CI runs these checks on pull requests and pushes. Each function/class should retain an explanatory docstring, and new logic should receive tests.

## Planned modules and next steps

- `preprocessing.py`: simple whitespace handling (team should decide preprocessing rules before training).
- `baseline.py`: keyword baseline with boundaries for words and phrases.
- `data_prep.py`: cleans `Master_file.xlsx` and splits it into train/test CSVs by video.
- `naive_bayes.py`: CountVectorizer + MultinomialNB using tunable alpha (Lidstone smoothing when `0 < alpha < 1`), cross-validated setting selection, and the most slang-indicative features.
- `evaluation.py`: binary classification metrics.
- `collection.py`: placeholder for *approved* Reddit/YouTube collection, not a functioning scraper.
- `transformer.py`: placeholder for future transformer training/evaluation.
- `cli.py`: reproducible entry points for the implemented steps.

Before submission: obtain and document data access, agree on an annotation guide and adjudication process, complete transformer experiments, compare on the same test set, add richer tests, connect the final CLI workflow, include required figures and the final presentation, and verify a clean setup can reproduce the reported results.

## Collaborating

Create feature branches (e.g., `data-collection`, `baseline`, `transformer`, `documentation`), commit individual changes, push, and open pull requests for review. Everyone should contribute identifiable commits. Do **not** commit `.env` or data files through ordinary Git; use Git LFS or approved cloud distribution as appropriate to the source terms.

## Attribution and AI use

Team members should document dataset providers, papers, licenses, and the ways AI assistance was used, in keeping with the class and institution's requirements. This starter was generated with AI assistance and needs team review and adaptation.
