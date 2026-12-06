# Gen-Z Slang Identifier

**DSAN 5400 final project**  
**Team:** Laura Carbaugh, Nina Dukic, Anna Kowalchyk, Eamon Maloney

**Live demo:** https://hraacsj9ku7bkut3q6ptae.streamlit.app/#no-gen-z-slang-detected

If live demo fails, try rebooting in the streamlit window.

## Research question

Can a model identify whether a YouTube comment contains Gen-Z slang? We compare a majority-class baseline, a dictionary-based keyword baseline, bag-of-words Naive Bayes with Lidstone smoothing, and a fine-tuned BERTweet transformer. Every model is scored with precision, recall, and F1 on the slang class, using the same held-out set of 411 hand-labeled comments.

## What the package does

`genz_slang` is a Python package with a command-line interface (`genz-slang`) that runs the whole experiment:

1. **Downloads** the team's 2,000 hand-labeled YouTube comments and the slang/emoji dictionaries from Google Drive.
2. **Cleans and splits** the comments into train and test sets, keeping every video entirely on one side so models are tested on videos they have never seen.
3. **Trains and evaluates** four approaches, from a simple word list to a transformer, with the same metrics.
4. **Demonstrates** the trained Naive Bayes model in a Streamlit app where you paste a comment and see which words signal slang.

## Architecture

![Architecture diagram](docs/architecture.svg)

Editable source: [`docs/architecture.drawio`](docs/architecture.drawio), compatible with [draw.io](https://app.diagrams.net/).

Data flows from top to bottom. `download_data.py` fetches the labeled comments and dictionaries, `data_prep.py` splits the comments by video, the supervised models train on the training split, and `evaluation.py` scores them all on the test split. The CLI (`cli.py`) runs each step, and the Streamlit app (`app.py`) reuses the trained Naive Bayes model and the dictionary.

## Setup

Requirements: Git, Conda (recommended), Python 3.11 or 3.12.

```bash
git clone https://github.com/annakowalchyk/genz-slang-identifier.git
cd genz-slang-identifier
conda env create -f environment.yml
conda activate genz-slang
```

The environment installs the package with its test (`dev`) and Streamlit (`app`) extras. The transformer needs PyTorch and Hugging Face Transformers, which are large, so they are a separate extra:

```bash
python -m pip install -e '.[transformer]'
```

Alternatively, in an activated compatible Python environment, run `python -m pip install -e '.[dev,app,transformer]'`.

## Data access and provenance

**Data is not stored in this repository.** The labeled comments and both dictionaries are shared on Google Drive, and the package downloads them:

```bash
python -m genz_slang.download_data --prepare
```

This saves `Master_file.xlsx`, `slang_dictionary.csv`, and `emoji_dictionary.csv` in `data/raw/`, merges the two dictionaries into `combined_dictionary.csv`, and runs `prepare-data` to write `labeled_sentences.csv`, `train.csv`, and `test.csv` to `data/processed/`. Both folders are excluded by `.gitignore`.

| Dataset | Size |
|---|---|
| Labeled comments | 2,000 from 41 videos in 5 categories (14.3% contain slang) |
| Train split | 1,589 comments from 33 videos |
| Test split | 411 comments from 8 videos (59 contain slang) |
| Combined dictionary | 218 entries (145 slang terms, 73 emojis) |

The comments were collected with the YouTube Data API (`collection.py`, which needs a `YOUTUBE_API_KEY` in a local `.env` file) and labeled by the team in `Master_file.xlsx`, one tab per video category. In mid-to-late November 2026, the team manually searched for each category and selected recent videos with several comments. The dataset contains 400 labeled comments per category. Both dictionaries were sourced from pre-existing GitHub dictionary resources; the exact original repository URLs and licenses remain unverified. Emoji-only comments could receive a positive label when the team judged their usage to be slang. A labeled comment has these columns:

| column | meaning |
|---|---|
| `text` | comment text |
| `label` | `1` = Gen-Z slang present, `0` = absent |
| `video_id`, `category`, `comment_id` | provenance, used to split by video |

Sources, links, and dataset details are in [`docs/data_sources.md`](docs/data_sources.md). See [annotation guidelines](docs/annotation_guidelines.md) for the labeling procedure and its limitations.

## Command-line interface

After installation, run `genz-slang --help` (or `python -m genz_slang --help`).

To check package operation:

```bash
genz-slang status
```

To check a single sentence against the dictionary:

```bash
genz-slang predict-baseline --text "That song is lowkey amazing" --lexicon data/raw/combined_dictionary.csv
```

### Reproducing the results

Run these from the repository root, in order. Evaluation commands print their metrics as JSON.

1. **Download and prepare the data.** Reads the five category tabs of `Master_file.xlsx` (not COMBINED), repairs garbled characters, and sets aside rows whose label is blank or not 0/1 in `needs_label.csv`. It then holds out about 20% of comments as the test set, keeping every video entirely in train or entirely in test. `--seed` (default 42) fixes the split.

   ```bash
   python -m genz_slang.download_data --prepare
   ```

2. **Baselines.** The majority-class baseline always predicts "no slang". The keyword baseline predicts slang when any dictionary term or emoji appears, matched on word boundaries.

   ```bash
   genz-slang evaluate-majority --train-csv data/processed/train.csv \
       --test-csv data/processed/test.csv
   genz-slang evaluate-baseline --csv data/processed/test.csv \
       --lexicon data/raw/combined_dictionary.csv --predictions artifacts/baseline_predictions.csv
   genz-slang evaluate-baseline --csv data/processed/test.csv \
       --lexicon data/raw/slang_dictionary.csv
   ```

   The last command repeats the baseline with the text-only dictionary, to measure the effect of including emojis.

3. **Naive Bayes.** Choose the smoothing parameter alpha on the training split only, using 5-fold cross-validation grouped by `video_id`. The test split is not touched. In the standalone exploratory search, alpha = 0.1 had the best mean F1 (0.439). This search used the default CountVectorizer, whereas the final classifier uses custom preprocessing and tokenization. We retained alpha = 0.1 for the reported experiment; the exploratory CV score does not establish that this is the optimal alpha for the final pipeline.

   ```bash
   python -m genz_slang.tune_nb
   ```

   Then train with that alpha and evaluate once on the test split. Training logs the words that most strongly signal slang, and `--predictions` saves each test comment with its prediction for error analysis.

   ```bash
   genz-slang train-nb --csv data/processed/train.csv --output artifacts/naive_bayes.joblib \
       --alpha 0.1
   genz-slang evaluate-nb --csv data/processed/test.csv --model artifacts/naive_bayes.joblib \
       --predictions artifacts/nb_predictions.csv
   ```

   `genz-slang tune-nb --csv data/processed/train.csv` runs a wider search that also compares n-grams and class priors.

4. **Transformer.** Fine-tunes `vinai/bertweet-base`, a transformer pretrained on tweets, for 3 epochs (learning rate 2e-5, batch size 8, max length 128, seed 42). A GPU is recommended; on a CPU, training takes much longer. Results can vary slightly across hardware.

   ```bash
   genz-slang train-transformer --csv data/processed/train.csv --output artifacts/transformer
   genz-slang evaluate-transformer --csv data/processed/test.csv --model artifacts/transformer
   ```

   `--class-weights` weights the loss toward the rarer slang class. The results below use the defaults.

The training commands do **not** split data themselves; `prepare-data` makes the split once, by video, so every model is trained and tested on the same comments.

## Results

Scores on the 411-comment test set (59 contain slang). Precision, recall, and F1 are for the slang class.

| Model | Precision | Recall | F1 | Accuracy | Macro F1 |
|---|---|---|---|---|---|
| Majority class | 0.000 | 0.000 | 0.000 | 0.856 | 0.461 |
| Keyword baseline (text-only dictionary) | 0.375 | 0.153 | 0.217 | 0.842 | 0.564 |
| Keyword baseline (text + emoji dictionary) | 0.286 | 0.203 | 0.238 | 0.813 | 0.565 |
| Naive Bayes (alpha = 0.1) | 0.517 | 0.508 | 0.513 | 0.861 | 0.716 |
| **BERTweet transformer** | **0.778** | **0.593** | **0.673** | **0.917** | **0.813** |

| Model | Slang found (of 59) | Slang missed | False alarms (of 352) |
|---|---|---|---|
| Keyword baseline (text + emoji) | 12 | 47 | 30 |
| Naive Bayes | 30 | 29 | 28 |
| BERTweet transformer | 35 | 24 | 10 |

**Key findings**

- **Accuracy is misleading here.** Only 14% of comments contain slang, so always predicting "no slang" is 85.6% accurate but finds nothing. F1 on the slang class is the main metric.
- **A fixed dictionary struggles.** Words and emojis such as "cap" or 💀 have ordinary meanings too, and new slang is missing from the list. Adding emojis found 3 more slang comments but caused 15 more false alarms.
- **Learning from labeled data helps.** Naive Bayes more than doubles the dictionary's F1 (0.238 to 0.513). Its strongest slang signals include *bro*, *wtf*, *tf*, *unc*, *💀*, *ngl*, *fr*, and *goated*; *bro*, *wtf*, *tf*, *unc*, and *goated* are not in the dictionary. It also picks up incidental words such as *she's*.
- **BERTweet achieved the strongest observed performance.** BERTweet reads words in context rather than as a bag of words, and has the best precision, recall, and F1. It still misses 24 of the 59 slang comments.

## Limitations

The dataset is a purposive sample of recent YouTube videos, not a random sample of YouTube comments or verified Gen-Z authors. Labels depend on human interpretation of slang, including emoji-only usage, and formal inter-annotator agreement was not documented. The held-out set includes only eight videos and 59 slang comments, so the results should not be generalized beyond similar data without further evaluation. The original GitHub dictionary sources and licenses have not been confirmed, and the shared data files are not pinned to an immutable snapshot. The exploratory Naive Bayes tuning pipeline differs from the final training pipeline, as described above.

## Interactive comment checker

A Streamlit app lets you paste a YouTube comment and see the Naive Bayes verdict and estimated slang probability, which dictionary terms it contains (highlighted, with definitions), and which words pushed the model toward slang. If the data or model is missing, the app downloads the data and trains the model itself on first launch.

```bash
streamlit run src/genz_slang/app.py
```

## Logging

Major operational modules use Python's `logging` module. The CLI shows `INFO` messages by default; `--verbose` adds `DEBUG` detail, and `--log-file` also saves the messages to a file. Both options go **before** the subcommand:

```bash
genz-slang --verbose --log-file logs/run.log train-nb --csv data/processed/train.csv \
    --output artifacts/naive_bayes.joblib --alpha 0.1
```

Log messages go to standard error and results go to standard output, so the JSON metrics can be saved without log lines mixed in. `logs/` is excluded by `.gitignore`.

## Testing and formatting

```bash
python -m pytest
ruff check .
ruff format --check .
```

CI runs these checks on pull requests and pushes. Transformer tests are skipped unless the `transformer` extra is installed; CI installs it, so they always run there. Each function/class has an explanatory docstring, and new logic should receive tests.

## Package structure

- `cli.py`: the `genz-slang` command-line interface and logging setup.
- `download_data.py`: downloads the labeled comments and dictionaries from Google Drive and combines the dictionaries.
- `collection.py`: collects top-level comments from YouTube videos with the YouTube Data API.
- `data_prep.py`: cleans `Master_file.xlsx` and splits it into train/test CSVs by video.
- `preprocessing.py`: light text normalization that keeps slang-relevant features such as emojis and punctuation.
- `baseline.py`: `KeywordBaseline`, dictionary matching with boundaries for words and phrases.
- `naive_bayes.py`: CountVectorizer + MultinomialNB with tunable alpha (Lidstone smoothing when `0 < alpha < 1`), cross-validated setting selection, and the most slang-indicative features.
- `tune_nb.py`: grid search over alpha with grouped cross-validation, used to choose the reported Naive Bayes setting.
- `transformer.py`: `TransformerConfig` and BERTweet fine-tuning, prediction, saving, and evaluation.
- `evaluation.py`: shared binary classification metrics and the majority-class baseline.
- `app.py`: the Streamlit comment checker.

## Collaborating

Create feature branches (e.g., `data-collection`, `baseline`, `transformer`, `documentation`), commit individual changes, push, and open pull requests for review. Everyone should contribute identifiable commits. Do **not** commit `.env` or data files through ordinary Git; the data is distributed through Google Drive instead.

## Attribution and AI use

We used **Claude Code** throughout development to write and debug code, write tests, and draft this documentation and the architecture diagram. The team reviewed, tested, and edited all AI-generated code, and the hand labeling of the comments was done by the team. BERTweet is from [Nguyen et al. (2020)](https://aclanthology.org/2020.emnlp-demos.2/), loaded through Hugging Face Transformers. Dataset sources are listed in [`docs/data_sources.md`](docs/data_sources.md).
