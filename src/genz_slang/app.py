"""Streamlit app: paste a YouTube comment and check it for Gen-Z slang.

Run from the repository root after downloading the data and training the model::

    streamlit run src/genz_slang/app.py
"""

import html
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from genz_slang.baseline import KeywordBaseline
from genz_slang.naive_bayes import load_model, preprocess_for_nb, tokenize_for_nb
from genz_slang.preprocessing import normalize_text

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts" / "naive_bayes.joblib"
LEXICON_PATH = ROOT / "data" / "raw" / "combined_dictionary.csv"
LOGGER = logging.getLogger(__name__)

EXAMPLES = {
    "Slang-heavy": "ngl this song is lowkey goated fr 💀 no cap",
    "Plain": "Great explanation, the part about the budget was really helpful.",
    "Subtle": "bro really thought he ate with that outfit",
}


@st.cache_resource
def load_resources():
    """Load the trained Naive Bayes model and the slang dictionary once per session."""
    model = load_model(MODEL_PATH) if MODEL_PATH.exists() else None
    lexicon = None
    if LEXICON_PATH.exists():
        frame = pd.read_csv(LEXICON_PATH).dropna(subset=["keyword"])
        frame["keyword"] = frame["keyword"].astype(str).str.strip()
        frame = frame[frame["keyword"] != ""]
        lexicon = dict(zip(frame["keyword"], frame["description"].fillna("")))
    return model, lexicon


def dictionary_matches(text: str, lexicon: dict[str, str]) -> list[tuple[int, int, str, str]]:
    """Return (start, end, term, description) for each dictionary hit, longest terms first."""
    terms = list(lexicon)
    baseline = KeywordBaseline(terms)
    value = normalize_text(text)
    hits = []
    for term, pattern in zip(terms, baseline.patterns):
        for m in pattern.finditer(value):
            hits.append((m.start(), m.end(), term, lexicon[term]))
    # Keep non-overlapping hits, preferring longer phrases (e.g. "no cap" over "cap")
    hits.sort(key=lambda h: (-(h[1] - h[0]), h[0]))
    kept: list[tuple[int, int, str, str]] = []
    for hit in hits:
        if all(hit[1] <= k[0] or hit[0] >= k[1] for k in kept):
            kept.append(hit)
    return sorted(kept)


def highlight(text: str, hits: list[tuple[int, int, str, str]]) -> str:
    """Return HTML for the normalized comment with dictionary hits highlighted."""
    value = normalize_text(text)
    parts, pos = [], 0
    for start, end, _, desc in hits:
        parts.append(html.escape(value[pos:start]))
        parts.append(
            f'<mark title="{html.escape(desc)}" style="background:#ffd54f;'
            f'border-radius:4px;padding:0 3px">{html.escape(value[start:end])}</mark>'
        )
        pos = end
    parts.append(html.escape(value[pos:]))
    return "".join(parts)


def word_signals(model, text: str) -> pd.DataFrame:
    """Score each known word in the comment by how strongly it points toward slang."""
    vectorizer = model.named_steps["counts"]
    classifier = model.named_steps["classifier"]
    vocab = vectorizer.vocabulary_
    slang = list(classifier.classes_).index(1)
    other = list(classifier.classes_).index(0)
    log_ratio = classifier.feature_log_prob_[slang] - classifier.feature_log_prob_[other]
    rows = {}
    for token in tokenize_for_nb(preprocess_for_nb(text)):
        if token in vocab and token not in rows:
            rows[token] = float(log_ratio[vocab[token]])
    frame = pd.DataFrame({"word": list(rows), "slang signal": list(rows.values())})
    return frame.sort_values("slang signal", ascending=False, ignore_index=True)


st.set_page_config(page_title="Gen-Z Slang Identifier", page_icon="💬", layout="centered")
st.title("💬 Gen-Z Slang Identifier")
st.caption("Paste a YouTube comment to check whether it contains Gen-Z slang.")


@st.cache_resource
def prepare_app_resources():
    """Use the project's existing data preparation and NB training code."""

    if not LEXICON_PATH.exists() or not MODEL_PATH.exists():
        LOGGER.info("Model or dictionary missing; downloading and preparing data")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "genz_slang.download_data",
                "--prepare",
            ],
            cwd=ROOT,
            check=True,
        )

    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Training Naive Bayes model for the app")

        subprocess.run(
            [
                sys.executable,
                "-m",
                "genz_slang",
                "train-nb",
                "--csv",
                "data/processed/train.csv",
                "--output",
                str(MODEL_PATH),
                "--alpha",
                "0.25",
                "--ngram-range",
                "unigram",
            ],
            cwd=ROOT,
            check=True,
        )


try:
    with st.spinner("Preparing model and slang dictionary..."):
        prepare_app_resources()
except subprocess.CalledProcessError:
    LOGGER.exception("Preparing the model or dictionary failed")
    st.error(
        "Could not prepare the model or dictionary. "
        "Check the Streamlit deployment logs and Google file permissions."
    )
    st.stop()

model, lexicon = load_resources()

if model is None or lexicon is None:
    st.error("Model or dictionary is still missing after preparation.")
    st.stop()

if "comment" not in st.session_state:
    st.session_state.comment = ""

cols = st.columns(len(EXAMPLES))
for col, (name, example) in zip(cols, EXAMPLES.items()):
    if col.button(f"Try: {name}", width="stretch"):
        st.session_state.comment = example

comment = st.text_area(
    "YouTube comment", key="comment", height=120, placeholder="Paste a comment here…"
)

if comment.strip():
    probability = float(model.predict_proba([comment])[0][list(model.classes_).index(1)])
    is_slang = probability >= 0.5
    hits = dictionary_matches(comment, lexicon)

    if is_slang:
        st.success(f"### ✅ Contains Gen-Z slang\nNaive Bayes confidence: **{probability:.0%}**")
    else:
        st.info(f"### ❌ No Gen-Z slang detected\nSlang probability: **{probability:.0%}**")
    st.progress(probability)

    left, right = st.columns(2)
    with left:
        st.subheader("Dictionary matches")
        if hits:
            st.markdown(highlight(comment, hits), unsafe_allow_html=True)
            for _, _, term, desc in hits:
                st.markdown(f"- **{term}** — {desc}" if desc else f"- **{term}**")
        else:
            st.write("No terms from the slang/emoji dictionary found.")
    with right:
        st.subheader("Model word signals")
        signals = word_signals(model, comment)
        if signals.empty:
            st.write("None of these words appeared in the training data.")
        else:
            st.dataframe(
                signals.head(10).style.format({"slang signal": "{:+.2f}"}),
                hide_index=True,
                width="stretch",
            )
            st.caption("Positive = pushes toward slang; negative = pushes away.")

    with st.expander("How this works"):
        st.markdown(
            "- **Verdict** comes from the project's Naive Bayes classifier, trained on the "
            "team's labeled YouTube comments (`artifacts/naive_bayes.joblib`).\n"
            "- **Dictionary matches** come from the keyword baseline using "
            "`data/raw/combined_dictionary.csv` (slang + emoji). The two can disagree: "
            "the dictionary flags any listed term, while the model weighs context."
        )
