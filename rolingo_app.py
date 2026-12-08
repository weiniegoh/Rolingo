"""Rolingo Streamlit interface.

Run with: streamlit run rolingo_app.py
Place the model exports and the Colab validation, test, and recommender files next to this file.
Place the evaluated Colab rolingo_assets.json beside this file for learner vocabulary and next-word suggestions.
The Results panel calculates macro and weighted Precision, Recall and F1 from `stage7_independent_test_predictions.csv` (or reads the optional extended metrics CSV).
"""

import json
import random
import re
from html import escape
from pathlib import Path
from pickle import UnpicklingError

import altair as alt
import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


LSTM_LABEL = "Character LSTM"
MODEL_EXPORTS = {
    "Logistic Regression": (
        "stage6_model1_logistic_raw.joblib",
        "Model 1 — Character N-gram + Logistic Regression",
    ),
    LSTM_LABEL: (
        "stage6_model2_char_lstm.pt",
        "Model 2 — Character-Level LSTM Encoder-Decoder",
    ),
    "Linear SVM": (
        "stage6_model3_char_ngram_linear_svm.joblib",
        "Model 3 — Character N-gram + Linear SVM",
    ),
}
MODEL_EXPORT_ALIASES = {
    "Logistic Regression": ("stage6_model1_logistic_raw.joblib",),
    LSTM_LABEL: ("stage6_model2_char_lstm.pt",),
    "Linear SVM": ("stage6_model3_char_ngram_linear_svm.joblib",),
}
COMPARISON_FILE = "stage6_6_three_model_dictionary_ablation_long.csv"
TEST_COMPARISON_FILE = "stage7_independent_test_model_comparison.csv"
TEST_PREDICTIONS_FILE = "stage7_independent_test_predictions.csv"
RECOMMENDER_METRICS_FILE = "stage8_streamlit_recommender_metrics.csv"
UNSEEN_GROUP_FILE = "stage7_independent_test_unseen_group_summary.csv"
EXTENDED_METRICS_FILE = "stage7_independent_test_extended_metrics.csv"
GENERALISATION_FILE = "lemma_generalisation.csv"
LEMMA_ANALYTICS_FILE = "lemma_metrics_and_baseline.csv"
LEMMA_EXAMPLES_FILE = "lemma_prediction_examples.csv"
RECOMMENDER_BASELINE_FILE = "recommender_baseline_comparison.csv"
RECOMMENDER_EXAMPLES_FILE = "recommender_examples.csv"

RESULT_NAVY = "#285675"
RESULT_TEAL = "#23796D"
RESULT_SLATE = "#64748B"
RESULT_RUST = "#A75A36"
MODEL_COLOURS = [RESULT_NAVY, RESULT_TEAL, RESULT_SLATE]
CONDITION_COLOURS = [RESULT_NAVY, RESULT_TEAL]

CONDITIONS = {
    "Without Dictionary Preprocessing": "Without dictionary",
    "With Dictionary Preprocessing": "With dictionary",
}
# Same token pattern as tokenize_raw in the notebook.
TOKEN_PATTERN = re.compile(r"\d+(?:[.,]\d+)+|[^\W_]+(?:[-'’][^\W_]+)*", re.UNICODE)
EXAMPLE = "Jange lupe bawok payung kalau hujo."
MAX_INPUT_CHARS = 2000
RECOMMENDER_EXAMPLE = "aku nak"
QUIZ_QUESTIONS_PER_ROUND = 5
PAGE_STYLE = """
<style>
.stApp { background: #f7faf8; color: #182d25; }
[data-testid="stHeader"] { background: #f7faf8; }
[data-testid="stAppViewContainer"] .block-container { max-width: 1180px; padding: 2.2rem 1.5rem 4rem; }
.rolingo-brand {
    display: flex; align-items: center; gap: .65rem;
    font-size: 2.50rem; line-height: 1.1; font-weight: 850;
    letter-spacing: -.04em; color: #172d2d; min-height: 2.8rem;
}
.rolingo-mark {
    display: inline-grid; place-items: center; width: 2.25rem; height: 2.25rem;
    border-radius: .65rem; background: #225b56; color: #fff;
    font-size: 1.2rem; transform: rotate(-7deg);
}
.rolingo-hero {
    position: relative; overflow: hidden; isolation: isolate;
    background: #dbf2e6; color: #182d25; border-radius: 1.4rem;
    padding: clamp(1.4rem, 5vw, 2.6rem); margin: .2rem 0 .65rem;
    animation: rolingo-appear .25s ease-out both;
}
.rolingo-hero.learner { background: #ffede6; }
.rolingo-hero.results { background: #e9efff; }
.rolingo-hero::after {
    content: ""; position: absolute; z-index: -1; width: 9rem; height: 9rem;
    right: -1rem; top: -2rem; border: 1.3rem solid #aedbc6; border-radius: 50%;
}
.rolingo-hero.learner::after { border-color: #facbbc; }
.rolingo-hero.results::after { border-color: #c7d5fa; }
.rolingo-hero h1 {
    padding: 0; margin: 0 0 .45rem; line-height: 1.06; color: #182d25;
    font-size: clamp(2rem, 6vw, 3rem); letter-spacing: -.05em;
}
.rolingo-hero p { max-width: 33rem; margin: 0; color: #31473c; }
[data-testid="stRadio"] [role="radiogroup"] { gap: .55rem; flex-wrap: wrap; }
[data-testid="stRadio"] label {
    background: #fff; border: 1px solid #d7e4db; border-radius: 2rem;
    padding: .3rem .85rem .3rem .55rem; margin: 0; color: #182d25;
}
[data-testid="stRadio"] label:has(input:checked) { background: #dbf2e6; border-color: #4d866e; }
[data-testid="stRadio"] label p, [data-testid="stTextArea"] label p { color: #182d25; }
.st-key-main_navigation {
    padding: .6rem 0 .85rem;
    border-bottom: 1px solid #dce5e0;
}
.st-key-main_navigation button, .st-key-results_navigation button {
    width: 100%; min-height: 2.8rem; border-radius: .65rem; white-space: normal;
}
.st-key-main_navigation button p, .st-key-results_navigation button p { font-weight: 750; }
.st-key-main_navigation button[kind="secondary"] {
    border-color: transparent; background: transparent;
}
.st-key-main_navigation button[kind="primary"] {
    color: #174b47; border-color: #c9e3d8; background: #e4f2ec;
}
.st-key-main_navigation button:hover { border-color: #aacabc; background: #edf6f1; color: #174b47; }

.rolingo-tool-intro {
    text-align: center; padding: clamp(2.9rem, 8vw, 5.5rem) 0 clamp(1.65rem, 4vw, 2.75rem);
}
.rolingo-tool-intro h1 {
    margin: 0 auto .8rem; padding: 0; max-width: 20ch;
    font-size: clamp(2.45rem, 6vw, 4.45rem); line-height: 1.02;
    letter-spacing: -.06em; color: #172d2d;
    text-wrap: balance;
}
.rolingo-tool-intro p {
    color: #48605c; font-size: clamp(1rem, 2.1vw, 1.18rem);
    max-width: 44ch; margin: 0 auto; text-wrap: pretty;
}
.st-key-home_cards {
    padding: clamp(.75rem, 2vw, 1.3rem);
    border: 1px solid #e1e9e3; border-radius: 1.35rem; background: #edf3ee;
}
.st-key-home_cards button {
    width: 100%; min-height: 13rem; padding: 1.2rem;
    display: flex; flex-direction: column; align-items: flex-start; justify-content: flex-start;
    gap: .9rem; text-align: left; white-space: normal; position: relative;
    background: #fff; color: #223a38; border: 1px solid #d9e5df;
    border-radius: 1rem; box-shadow: 0 3px 8px rgba(27, 54, 46, .05);
}
.st-key-home_cards button::after {
    content: "↗" / ""; position: absolute; top: 1.2rem; right: 1.2rem;
    color: var(--tool-color, #225b56); font-size: 1.05rem;
}
.st-key-home_cards button [data-testid="stIconMaterial"] {
    display: inline-grid; place-items: center; width: 2.65rem; height: 2.65rem;
    border-radius: .75rem; color: var(--tool-color, #225b56);
    background: var(--tool-background, #e3f4eb); font-size: 1.45rem;
}
.st-key-home_cards button p { font-size: .95rem; line-height: 1.4; margin: 0; }
.st-key-home_cards button strong {
    display: inline-block; margin-bottom: .4rem; color: #172d2d; font-size: 1.15rem;
}
.st-key-home_cards button:hover {
    background: #fff; border-color: var(--tool-color, #225b56);
    color: #223a38; transform: translateY(-3px);
}
.st-key-home_card_lemma { --tool-color: #235c56; --tool-background: #e4f3ed; }
.st-key-home_card_vocabulary { --tool-color: #584b8a; --tool-background: #f0ecfa; }
.st-key-home_card_quiz { --tool-color: #8a491d; --tool-background: #faf0df; }
.st-key-home_card_results { --tool-color: #325882; --tool-background: #e8eff8; }
.st-key-home_cards button:focus-visible, .st-key-main_navigation button:focus-visible,
.st-key-results_navigation button:focus-visible {
    outline: 3px solid #225b56; outline-offset: 3px;
}
[data-testid="stTabs"] button { font-size: 1rem; font-weight: 700; padding: .7rem 1rem; }
[data-testid="stTabs"] [aria-selected="true"] { color: #205f48; }
[data-testid="stTextArea"] textarea {
    background: #fff; color: #182d25; border-radius: .65rem;
}
[data-testid="stTextArea"] textarea::placeholder { color: #53645b; opacity: 1; }
[data-testid="stTextArea"] [data-baseweb="textarea"] {
    background: #fff; border-color: #adc0b4; border-radius: .75rem;
}
.stButton button {
    border-radius: .7rem; color: #205f48; background: #fff;
    border-color: #91ac9e; transition: background .15s, transform .15s;
}
.stButton button[kind="primary"] { color: #fff; background: #205f48; border-color: #205f48; }
.stButton button:hover { background: #e7f5ed; color: #182d25; transform: translateY(-1px); }
.stButton button[kind="primary"]:hover { background: #174735; color: #fff; }
[data-testid="stExpander"] summary { border-radius: .7rem; }
@keyframes rolingo-appear { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: translateY(0); } }
@media (prefers-reduced-motion: reduce) {
    .rolingo-hero { animation: none; }
    .stButton button { transition: none; }
}
.rolingo-sentence-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: .8rem; margin-bottom: .25rem;
}
.rolingo-sentence {
    background: #fff; border: 1px solid #d6e4da; border-radius: 1rem;
    padding: 1rem 1.15rem; color: #182d25; overflow-wrap: anywhere;
}
.rolingo-sentence.safe { background: #e8f8ed; border-color: #b6dcc4; }
.rolingo-sentence.model { background: #fff; border-left: .25rem solid #7a9b8a; margin-top: .35rem; }
.rolingo-kicker { font-size: .76rem; font-weight: 800; letter-spacing: .055em; color: #3b6250; text-transform: uppercase; }
.rolingo-sentence p { white-space: pre-wrap; margin: .45rem 0 0; line-height: 1.7; font-size: clamp(1.05rem, 3.2vw, 1.3rem); color: #182d25; }
.rolingo-reviewed { border-radius: .32rem; background: #d7f0de; color: #174735; padding: .12em .24em; font-weight: 650; }
.rolingo-unverified { border-radius: .32rem; background: #fff0ce; color: #684407; padding: .12em .24em; border-bottom: 1px dotted #9a610c; }
.rolingo-highlight-key { display: flex; flex-wrap: wrap; gap: .55rem 1.1rem; margin: .55rem 0 1rem; color: #31473c; font-size: .92rem; }
.rolingo-grouped-results table { width: 100%; }
.rolingo-grouped-results th[scope="rowgroup"] { vertical-align: top; background: #f7faf8; font-weight: 700; }
.rolingo-grouped-results tbody + tbody tr:first-child > * { border-top: 2px solid #cbd9d1; }
.rolingo-grouped-results td.result-number { text-align: right; font-variant-numeric: tabular-nums; }
.rolingo-table { overflow: auto; max-height: 28rem; border: 1px solid #d6e4da; border-radius: .9rem; }
.rolingo-table:focus-visible { outline: 2px solid #205f48; outline-offset: 3px; }
.rolingo-table table { width: 100%; margin: 0; border-collapse: separate; border-spacing: 0; }
.rolingo-table td, .rolingo-table th { padding: .6rem .8rem; text-align: left; color: #182d25; white-space: nowrap; }
.rolingo-table tbody tr:nth-child(odd) { background: #fff; }
.rolingo-table thead th { position: sticky; top: 0; z-index: 1; background: #e8f3eb; }
.rolingo-lex {
    background: #fff; border: 1px solid #e1ddd5; border-radius: 1.15rem; padding: 1.2rem;
    margin-bottom: .8rem; animation: rolingo-appear .25s ease-out both; color: #182d25;
}
.rolingo-lex h3 { margin: .2rem 0 .65rem; padding: 0; font-size: 1.75rem; color: #182d25; }
.rolingo-lex-tags { display: flex; flex-wrap: wrap; gap: .5rem; margin-bottom: 1rem; }
.rolingo-lex-tags span { background: #e6f4eb; color: #20523e; border-radius: 2rem; padding: .25rem .65rem; font-size: .86rem; }
.rolingo-lex p { margin: .3rem 0 .8rem; color: #182d25; white-space: pre-wrap; overflow-wrap: anywhere; }
.rolingo-lex-example { margin-top: .6rem; background: #fff1e9; border-left: .22rem solid #c87355; border-radius: .55rem; padding: .75rem .85rem; }
.rolingo-lex-example p { margin-bottom: 0; }
.st-key-rolingo_study { max-width: 820px; margin-inline: auto; }
.st-key-study_navigation button { min-height: 3.15rem; font-weight: 750; }
.rolingo-flashcard {
    background: #f0edf9; border: 1px solid #dcd4ee; border-radius: 1.15rem;
    padding: clamp(1.2rem, 4vw, 2rem); margin: .35rem 0 .8rem;
}
.rolingo-flashcard-label { color: #58467e; font-size: .92rem; font-weight: 750; }
.rolingo-flashcard-word {
    color: #28213f; font-size: clamp(2rem, 6vw, 3.1rem);
    font-weight: 850; letter-spacing: -.04em; line-height: 1.1; margin: .5rem 0 0;
    overflow-wrap: anywhere;
}
.rolingo-quiz-feedback {
    border-left: .28rem solid #2f7561; border-radius: .75rem; background: #e9f5ee;
    color: #21473d; padding: .9rem 1.05rem; margin: .35rem 0 .65rem;
    overflow-wrap: anywhere;
}
.rolingo-quiz-feedback.missed { border-color: #a55b24; background: #fff2e4; color: #633b21; }
.rolingo-quiz-feedback p { margin: .35rem 0 0; }
.st-key-quiz_choices label { border-radius: .65rem; padding: .75rem .85rem; min-height: 3rem; }
.st-key-quiz_choices [role="radiogroup"] { gap: .55rem; }
.rolingo-nav-caption { color: #53645b; font-size: .9rem; margin: -.2rem 0 1rem; }
@media (max-width: 620px) { .rolingo-sentence-grid { grid-template-columns: 1fr; } }
@media (max-width: 890px) {
    .st-key-home_cards [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    .st-key-home_cards [data-testid="stColumn"] { min-width: 0; flex: 1 1 42%; }
}
@media (max-width: 700px) {
    .st-key-main_navigation [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    .st-key-main_navigation [data-testid="stColumn"] { min-width: 0; flex: 1 1 42%; }
    .st-key-main_navigation [data-testid="stColumn"]:first-child { flex-basis: 100%; }
}
@media (max-width: 500px) {
    .st-key-home_cards [data-testid="stColumn"] { flex: 1 1 100%; width: 100%; }
    .st-key-home_cards button { min-height: 10rem; }
}
@media (prefers-reduced-motion: reduce) { .rolingo-lex { animation: none; } }
</style>
"""


def locate_export(filename: str):
    paths = (Path(__file__).resolve().parent / filename, Path("/content") / filename)
    return next((path for path in paths if path.is_file()), None)


def locate_model_export(label: str):
    """Find the model file using current and earlier project export names."""
    candidates = MODEL_EXPORT_ALIASES.get(label, (MODEL_EXPORTS[label][0],))
    return next((path for name in candidates if (path := locate_export(name)) is not None), None)


@st.cache_resource(show_spinner=False)
def load_edit_model(path: str, modified_at: int):
    """Reload the project's Colab export when the file changes."""
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def load_lstm(path: str, modified_at: int):
    import torch
    from torch import nn

    class CharacterLevelLSTMEncoderDecoder(nn.Module):
        """Inference layers with the same parameter names as Colab Model 2."""

        def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, padding_idx):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
            self.encoder = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
            self.decoder = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
            self.output_layer = nn.Linear(hidden_dim, vocab_size)

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocabulary = checkpoint["char_vocabulary"]
    char_to_index = {char: index for index, char in enumerate(vocabulary)}
    model = CharacterLevelLSTMEncoderDecoder(
        len(vocabulary),
        checkpoint["embedding_dim"],
        checkpoint["hidden_dim"],
        checkpoint["num_layers"],
        char_to_index["<PAD>"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocabulary, char_to_index, checkpoint["max_word_chars"]


def predict_lstm(words, path):
    import torch

    model, vocabulary, char_to_index, max_chars = load_lstm(str(path), path.stat().st_mtime_ns)
    start = char_to_index["<SOS>"]
    end = char_to_index["<EOS>"]
    unknown = char_to_index["<UNK>"]
    ignored = {char_to_index["<PAD>"], unknown, start}

    predictions = []
    with torch.inference_mode():
        for word in words:
            ids = [char_to_index.get(char, unknown) for char in word[:max_chars]] + [end]
            # There is one unpadded word in this batch. Its last state includes EOS.
            source = torch.tensor([ids], dtype=torch.long)
            _, state = model.encoder(model.embedding(source))
            next_token = torch.tensor([[start]], dtype=torch.long)
            characters = []
            for _ in range(max_chars):
                decoded, state = model.decoder(model.embedding(next_token), state)
                next_token = model.output_layer(decoded).argmax(dim=-1)
                index = next_token.item()
                if index == end:
                    break
                if index not in ignored:
                    characters.append(vocabulary[index])
            predictions.append("".join(characters).strip() or word)

    return predictions


def predict_model(label, words, path):
    if label == LSTM_LABEL:
        return predict_lstm(words, path)

    model = load_edit_model(str(path), path.stat().st_mtime_ns)
    model_words = [str(word).strip().casefold() for word in words]
    return model.predict(model_words).astype(str).tolist()


def apply_edit_action(word: str, action: str) -> str:
    """Apply the edit classes produced by the notebook's Model 1."""
    if action == "KEEP":
        return word

    try:
        if action.startswith(("DROP_PREFIX:", "DROP_SUFFIX:")):
            operation, remove = action.split(":", maxsplit=1)
            count = int(remove)
            if not 0 < count < len(word):
                return word
            return word[count:] if operation == "DROP_PREFIX" else word[:-count]

        edit = json.loads(action)
        prefix = min(max(0, int(edit["prefix_length"])), len(word))
        suffix = min(max(0, int(edit["suffix_length"])), len(word) - prefix)
        return word[:prefix] + str(edit["replacement"]) + (word[-suffix:] if suffix else "")
    except (ValueError, TypeError, KeyError):
        return word


def set_example(page: str, example: str = EXAMPLE):
    st.session_state[f"{page}_input"] = example
    st.session_state[f"{page}_draft"] = example


def remember_input(page: str):
    st.session_state[f"{page}_draft"] = st.session_state[f"{page}_input"]


def text_input(page: str, label: str, placeholder: str):
    # Widget state is removed when its page is hidden. Keep a separate draft.
    widget_key = f"{page}_input"
    if widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state.get(f"{page}_draft", "")

    st.button("Try an example", icon=":material/lightbulb:", key=f"{page}_example", on_click=set_example, args=(page,))
    return st.text_area(
        label,
        key=widget_key,
        placeholder=placeholder,
        height=132,
        max_chars=MAX_INPUT_CHARS,
        on_change=remember_input,
        args=(page,),
    )


ASSET_FILE = "rolingo_assets.json"
GLOSSARY_FILE = "rolingo_glossary.csv"
PREPROCESSING_FILE = "rolingo_preprocessing.json.gz"
CONTEXT_BOUNDARY = re.compile(r"[.!?;\n]+")


@st.cache_data(show_spinner=False)
def read_assets(path: str, modified_at: int):
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Unexpected Rolingo asset format")
    if not (
        isinstance(data.get("learner"), list)
        and isinstance(data.get("dictionary"), dict)
        and isinstance(data.get("recommendations"), dict)
    ):
        raise ValueError("Incomplete Rolingo asset file")
    return data


def project_assets():
    path = locate_export(ASSET_FILE)
    if path is None:
        return {}
    try:
        return read_assets(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError, TypeError):
        st.warning(f"{ASSET_FILE} could not be read. You can regenerate it in Colab.")
        return {}


def learner_entries(assets):
    entries = {}
    for row in assets.get("learner", []):
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip()
            for key in ("word", "standard", "lemma", "meaning")
        ):
            continue
        word = row["word"].casefold().strip()
        entries[word] = {**row, "word": word, "example": str(row.get("example") or "")}
    return entries


@st.cache_data(show_spinner=False)
def read_glossary(path: str, modified_at: int):
    rows = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not {"word", "meaning"}.issubset(rows.columns):
        raise ValueError("Missing word or meaning column")
    definitions = {}
    for row in rows.to_dict("records"):
        word = " ".join(row["word"].casefold().split())
        meaning = row["meaning"].strip()
        if word and meaning:
            definitions[word] = (meaning, row.get("example", "").strip())
    return definitions


def learner_glossary():
    definitions = {}
    path = locate_export(GLOSSARY_FILE)
    if path is not None:
        try:
            definitions.update(read_glossary(str(path), path.stat().st_mtime_ns))
        except (OSError, ValueError, TypeError):
            st.warning(f"{GLOSSARY_FILE} could not be read. It needs word and meaning columns.")
    return definitions


def reviewed_spellings(assets):
    return assets.get("dictionary", {})


def matching_entries(text, entries, spellings, glossary):
    tokens = list(TOKEN_PATTERN.finditer(text))
    words = [token.group().casefold() for token in tokens]
    max_phrase = max((len(key.split()) for source in (entries, glossary, spellings) for key in source), default=1)
    matches = {}
    unmatched = {}
    position = 0
    while position < len(words):
        for size in range(min(max_phrase, len(words) - position), 0, -1):
            end = position + size
            if any(
                not text[tokens[i].end():tokens[i + 1].start()].isspace()
                or "\n" in text[tokens[i].end():tokens[i + 1].start()]
                for i in range(position, end - 1)
            ):
                continue
            key = " ".join(words[position:end])
            if key in entries:
                matches[key] = entries[key]
                position = end
                break

            standard = spellings.get(key, key)
            if standard in glossary:
                meaning, example = glossary[standard]
                matches[key] = dict(word=key, standard=standard, lemma=standard, meaning=meaning, example=example)
            elif standard != key and standard in entries:
                matches[key] = {**entries[standard], "word": key}
            else:
                continue
            position = end
            break
        else:
            word = words[position]
            if any(char.isalpha() for char in word):
                unmatched.setdefault(word, tokens[position].group())
            position += 1
    return list(matches.values()), list(unmatched.values())


def text_with_suggestion(text: str, word: str) -> str:
    cleaned = text.rstrip(" \t\r\n")
    if not cleaned:
        return word + " "
    if not text[-1].isspace():
        parts = re.split(r"(\s+)", cleaned)
        last_token = parts[-1].casefold()
        if word.casefold().startswith(last_token) and len(word) > len(last_token):
            parts[-1] = word
            return "".join(parts) + " "
    return cleaned + " " + word + " "


def append_suggestion(word: str):
    current = st.session_state.get("lemma_input", "")
    updated = text_with_suggestion(current, word)
    if len(updated) <= MAX_INPUT_CHARS:
        set_example("lemma", updated)


def recommend_words(text, recommendations):
    """Use the same two-word backoff and ranking evaluated in Colab Stage 8.2, with prefix filtering."""
    segment = CONTEXT_BOUNDARY.split(text.casefold())[-1]
    words = TOKEN_PATTERN.findall(segment)

    typing_prefix = bool(segment) and not segment[-1].isspace() and bool(words)
    prefix = words[-1] if typing_prefix else ""
    context_words = words[:-1] if typing_prefix else words

    for size in range(min(2, len(context_words)), -1, -1):
        context = " ".join(context_words[-size:]) if size else ""
        candidates = recommendations.get(context)
        if isinstance(candidates, list) and candidates:
            valid = [w for w in candidates if isinstance(w, str)]
            if prefix:
                matched = [w for w in valid if w.casefold().startswith(prefix) and len(w) > len(prefix)]
                if matched:
                    return matched[:3]
            else:
                return valid[:3]
    return []


def render_inline_ghost_editor(text: str, recommendations: dict):
    """Custom inline ghost-text editor with Tab-key completion."""
    recs_json = json.dumps(recommendations, ensure_ascii=False)
    text_json = json.dumps(text, ensure_ascii=False)
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{ font-family: "Source Sans Pro", -apple-system, BlinkMacSystemFont, sans-serif; background: transparent; }}
      .label-row {{
        display: flex; justify-content: space-between; align-items: center;
        margin-bottom: 6px; font-size: 14px; color: #182d25; font-weight: 500;
      }}
      .hint-badge {{
        font-size: 12px; color: #205f48; background: #e7f5ed;
        padding: 2px 8px; border-radius: 12px; border: 1px solid #b6dcc4;
      }}
      .editor-wrapper {{
        position: relative;
        width: 100%;
        height: 132px;
        background: #ffffff;
        border: 1.5px solid #adc0b4;
        border-radius: 12px;
        overflow: hidden;
        transition: border-color 0.15s;
      }}
      .editor-wrapper:focus-within {{
        border-color: #205f48;
        box-shadow: 0 0 0 1px #205f48;
      }}
      .shared-layer {{
        position: absolute;
        top: 0; left: 0; right: 0; bottom: 0;
        width: 100%; height: 100%;
        padding: 12px 14px;
        font-family: inherit;
        font-size: 16px;
        line-height: 1.55;
        letter-spacing: normal;
        word-wrap: break-word;
        white-space: pre-wrap;
        overflow-y: auto;
        border: none;
      }}
      #backdrop {{
        color: transparent;
        pointer-events: none;
        z-index: 1;
      }}
      .ghost-text {{
        color: #94a3b8;
        opacity: 0.75;
      }}
      #editor {{
        background: transparent;
        color: #182d25;
        caret-color: #182d25;
        resize: none;
        outline: none;
        z-index: 2;
      }}
      #editor::placeholder {{ color: #53645b; opacity: 1; }}
      .footer-bar {{
        display: flex; justify-content: space-between; align-items: center;
        margin-top: 6px; font-size: 12.5px; color: #53645b;
      }}
      #tab-pill {{
        display: none;
        background: #e8f8ed; color: #174735; border: 1px solid #91ac9e;
        border-radius: 6px; padding: 2px 8px; font-size: 12px; cursor: pointer;
        font-weight: 600;
      }}
      #tab-pill:hover {{ background: #d7f0de; }}
    </style>
    </head>
    <body>
      <div class="label-row">
        <span>Rojak text</span>
        <span class="hint-badge">Press <b>Tab</b> to accept inline suggestion</span>
      </div>
      <div class="editor-wrapper">
        <div id="backdrop" class="shared-layer"></div>
        <textarea id="editor" class="shared-layer" maxlength="{MAX_INPUT_CHARS}" placeholder="Type or paste a word, phrase or sentence…"></textarea>
      </div>
      <div class="footer-bar">
        <span id="status-tip">Type to see inline ghost completion (e.g. "aku nak s...")</span>
        <button id="tab-pill" type="button">Tab ⇥ Complete</button>
      </div>

      <script>
        const recs = {recs_json};
        const initialText = {text_json};
        const editor = document.getElementById("editor");
        const backdrop = document.getElementById("backdrop");
        const tabPill = document.getElementById("tab-pill");
        let currentGhost = "";
        let syncTimer = null;

        editor.value = initialText;

        function escapeHtml(str) {{
          return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
        }}

        function getGhostCompletion(val) {{
          if (!val) return "";
          if (editor.selectionStart !== val.length || editor.selectionEnd !== val.length) return "";

          const segments = val.toLowerCase().split(/[.!?;\\n]+/);
          const seg = segments[segments.length - 1];
          const tokens = seg.match(/\\d+(?:[.,]\\d+)+|[^\\W_]+(?:[-'’][^\\W_]+)*/gu) || [];
          const endsWithSpace = /\\s$/.test(seg);

          if (!endsWithSpace && tokens.length > 0) {{
            const prefix = tokens[tokens.length - 1];
            const ctxTokens = tokens.slice(0, -1);
            for (let size = Math.min(2, ctxTokens.length); size >= 0; size--) {{
              const ctx = size > 0 ? ctxTokens.slice(-size).join(" ") : "";
              const cands = recs[ctx] || [];
              const match = cands.find(w => w.toLowerCase().startsWith(prefix) && w.length > prefix.length);
              if (match) return match.slice(prefix.length);
            }}
          }} else if (endsWithSpace && tokens.length > 0) {{
            for (let size = Math.min(2, tokens.length); size >= 0; size--) {{
              const ctx = size > 0 ? tokens.slice(-size).join(" ") : "";
              const cands = recs[ctx] || [];
              if (cands.length > 0) return cands[0];
            }}
          }}
          return "";
        }}

        function updateBackdrop() {{
          const val = editor.value;
          currentGhost = getGhostCompletion(val);
          backdrop.innerHTML = escapeHtml(val) + (currentGhost ? '<span class="ghost-text">' + escapeHtml(currentGhost) + '</span>' : "");
          backdrop.scrollTop = editor.scrollTop;
          if (currentGhost) {{
            tabPill.style.display = "inline-block";
            tabPill.textContent = "Tab ⇥ +" + currentGhost;
          }} else {{
            tabPill.style.display = "none";
          }}
        }}

        function syncToStreamlit() {{
          const parentDoc = window.parent.document;
          const hiddenBox = parentDoc.querySelector('textarea[aria-label="rojak_sync_bridge"]');
          if (hiddenBox && hiddenBox.value !== editor.value) {{
            const nativeSetter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
            nativeSetter.call(hiddenBox, editor.value);
            hiddenBox.dispatchEvent(new Event("input", {{ bubbles: true }}));
          }}
        }}

        function acceptGhost() {{
          if (!currentGhost) return false;
          editor.value = editor.value + currentGhost + " ";
          updateBackdrop();
          syncToStreamlit();
          return true;
        }}

        editor.addEventListener("input", () => {{
          updateBackdrop();
          clearTimeout(syncTimer);
          syncTimer = setTimeout(syncToStreamlit, 250);
        }});

        editor.addEventListener("scroll", () => {{
          backdrop.scrollTop = editor.scrollTop;
        }});

        editor.addEventListener("click", updateBackdrop);
        editor.addEventListener("keyup", updateBackdrop);

        editor.addEventListener("keydown", (e) => {{
          if (e.key === "Tab" && currentGhost) {{
            e.preventDefault();
            acceptGhost();
          }}
        }});

        tabPill.addEventListener("click", () => {{
          editor.focus();
          acceptGhost();
        }});

        updateBackdrop();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=195)


def render_recommendations(text, assets):
    recommendations = assets.get("recommendations", {})
    if not recommendations:
        st.caption(f"Add `{ASSET_FILE}` beside the app to enable next-word suggestions.")
        return

    st.markdown("**Next-word suggestions**")
    st.button(
        "Try “aku nak”", key="recommendation_example",
        on_click=set_example, args=("lemma", RECOMMENDER_EXAMPLE),
    )
    suggestions = recommend_words(text, recommendations)
    if suggestions:
        columns = st.columns(len(suggestions))
        for index, (column, word) in enumerate(zip(columns, suggestions, strict=True)):
            column.button(
                word, key=f"suggestion_{index}", on_click=append_suggestion, args=(word,),
                width="stretch", disabled=len(text_with_suggestion(text, word)) > MAX_INPUT_CHARS,
            )
    else:
        st.caption("No suggestions for this text.")
    st.caption("Press Tab inside the box to accept inline gray completion, or click a word below to add it on the same line.")


def show_vocabulary(entries, assets):
    entered = text_input("learner", "What would you like to understand?", "Type a word or paste a message…")
    submitted = st.button("Look up words", icon=":material/search:", key="look_up", type="primary")
    if submitted:
        st.session_state["lookup_input"] = entered

    if st.session_state.get("lookup_input") != entered:
        return
    if not entered.strip():
        st.warning("Enter a word, phrase or message to look up.")
        return

    glossary = learner_glossary()
    matches, unmatched = matching_entries(entered, entries, reviewed_spellings(assets), glossary)
    if submitted:
        history = st.session_state.get("rolingo_lookup_history", [])
        matched_words = [row["word"] for row in matches if row["word"] in entries]
        st.session_state["rolingo_lookup_history"] = list(
            dict.fromkeys([*matched_words, *history])
        )

    lookup_words = recent_quiz_entries(entries)
    if lookup_words and len(quiz_entries_by_standard(entries)) >= 2:
        st.button(
            f"Practise my lookups · {len(lookup_words)} available",
            key="lookup_practice",
            icon=":material/quiz:",
            on_click=begin_lookup_practice,
            args=(entries,),
        )

    if not matches:
        st.info("No matching explanation was found.")
    else:
        st.subheader("Words in your message")
    has_context = len(TOKEN_PATTERN.findall(entered)) > 1
    for row in matches:
        usage = row.get("example") or (entered if has_context else "")
        usage_label = "Reviewed example" if row.get("example") else "From your message"
        example = (
            f'<div class="rolingo-lex-example"><div class="rolingo-kicker">{usage_label}</div>'
            f'<p dir="auto">{escape(usage)}</p></div>' if usage else ""
        )
        st.markdown(
            f'<article class="rolingo-lex"><div class="rolingo-kicker">Rojak word</div>'
            f'<h3>{escape(row["word"])}</h3>'
            f'<div class="rolingo-lex-tags"><span>Standard Malay · {escape(row["standard"])}</span>'
            f'<span>Lemma · {escape(row["lemma"])}</span></div>'
            f'<div class="rolingo-kicker">Meaning and explanation</div>'
            f'<p>{escape(row["meaning"])}</p>{example}</article>',
            unsafe_allow_html=True,
        )

    if unmatched:
        st.markdown("**No explanation found**")
        st.text(", ".join(unmatched))


def quiz_entries_by_standard(entries):
    """Keep one reviewed entry per distinct standard form, ignoring case."""
    by_standard = {}

    for entry in entries.values():
        word = str(entry.get("word", "")).strip()
        standard = str(entry.get("standard", "")).strip()

        if not word or not standard or word.casefold() == standard.casefold():
            continue

        by_standard.setdefault(
            standard.casefold(),
            {**entry, "word": word, "standard": standard},
        )

    return by_standard


def recent_quiz_entries(entries):
    lookup_history = st.session_state.get("rolingo_lookup_history", [])
    looked_up = {word: entries[word] for word in lookup_history if word in entries}
    return list(quiz_entries_by_standard(looked_up).values())[:QUIZ_QUESTIONS_PER_ROUND]


def start_quiz(entries, mode="quick"):
    by_standard = quiz_entries_by_standard(entries)
    if len(by_standard) < 2:
        return

    old_round = st.session_state.get("rolingo_practice_round")
    if mode == "lookups":
        targets = recent_quiz_entries(entries)
    elif mode == "retry":
        targets = [
            entry for (entry, _), answer in zip(old_round["questions"], old_round["answers"])
            if answer.casefold() != entry["standard"].casefold()
        ] if old_round else []
    else:
        pool = list(by_standard.values())
        targets = random.sample(pool, min(QUIZ_QUESTIONS_PER_ROUND, len(pool)))

    if not targets:
        return

    questions = []
    for entry in targets:
        correct = entry["standard"]
        candidates = [item["standard"] for key, item in by_standard.items() if key != correct.casefold()]
        options = [correct, *random.sample(candidates, min(3, len(candidates)))]
        random.shuffle(options)
        questions.append((entry, options))

    st.session_state["rolingo_practice_round"] = {
        "questions": questions,
        "answers": [],
        "index": 0,
        "id": old_round["id"] + 1 if old_round else 1,
        "mode": mode,
    }


def begin_lookup_practice(entries):
    select_navigation("rolingo_learner_view", "Quiz")
    start_quiz(entries, "lookups")


def render_quiz_summary(entries, quiz):
    reviewed = [
        (entry, answer, answer.casefold() == entry["standard"].casefold())
        for (entry, _), answer in zip(quiz["questions"], quiz["answers"], strict=True)
    ]
    correct = sum(is_correct for _, _, is_correct in reviewed)
    missed = len(reviewed) - correct
    st.subheader("Round complete")
    score, mistakes = st.columns(2)
    score.metric("Correct", f"{correct} / {len(reviewed)}")
    mistakes.metric("Incorrect", missed)

    st.markdown("#### Answer review")
    for index, (entry, answer, is_correct) in enumerate(reviewed, 1):
        status = "✓ Correct" if is_correct else "✗ Incorrect"
        with st.expander(f"{index}. {entry['word']} · {status}", expanded=not is_correct):
            st.text(f"Your answer: {answer}")
            st.text(f"Correct answer: {entry['standard']}")
            st.text(entry["meaning"])
            if entry.get("example"):
                st.caption(entry["example"])

    retry, new_round = st.columns(2)
    retry.button(
        "Retry Mistakes", key="retry_mistakes", width="stretch",
        type="primary", disabled=missed == 0, on_click=start_quiz, args=(entries, "retry"),
    )
    new_round.button(
        "Start a New Round", key="start_another_round", width="stretch",
        on_click=end_practice_round,
    )


def end_practice_round():
    st.session_state.pop("rolingo_practice_round", None)


def render_quiz(entries):
    if len(quiz_entries_by_standard(entries)) < 2:
        st.info("The quiz needs at least two reviewed words with different standard forms.")
        return

    quiz = st.session_state.get("rolingo_practice_round")
    if not quiz:
        st.markdown("### Choose your practice")
        quick, personal = st.columns(2)
        with quick:
            with st.container(border=True):
                st.markdown("**Quick Quiz**")
                st.caption(f"Up to {QUIZ_QUESTIONS_PER_ROUND} words from the reviewed vocabulary.")
                st.button(
                    "Start Quick Quiz", key="start_quick_practice", width="stretch",
                    type="primary", on_click=start_quiz, args=(entries,),
                )
        with personal:
            with st.container(border=True):
                available = len(recent_quiz_entries(entries))
                st.markdown("**Practise My Lookups**")
                st.caption(
                    f"{available} words ready from this session." if available
                    else "Look up a reviewed Rojak word to start your own round."
                )
                st.button(
                    "Start Lookup Practice", key="start_lookup_practice", width="stretch",
                    disabled=not available, on_click=start_quiz, args=(entries, "lookups"),
                )
        return

    total = len(quiz["questions"])
    index = quiz["index"]
    if index == total:
        render_quiz_summary(entries, quiz)
        return

    round_names = {"quick": "Quick Quiz", "lookups": "My Lookups", "retry": "Retry Mistakes"}
    st.progress(len(quiz["answers"]) / total, text=f"{round_names[quiz['mode']]} · Question {index + 1} of {total}")
    entry, options = quiz["questions"][index]
    st.markdown(
        '<section class="rolingo-flashcard">'
        '<div class="rolingo-flashcard-label">Choose the standard form</div>'
        f'<h2 class="rolingo-flashcard-word">{escape(entry["word"])}</h2></section>',
        unsafe_allow_html=True,
    )

    if len(quiz["answers"]) == index:
        with st.container(key="quiz_choices"):
            selected = st.radio(
                "Standard form", options, index=None, label_visibility="collapsed",
                key=f"study_answer_{quiz['id']}_{index}",
            )
        if st.button("Check Answer", type="primary", disabled=selected is None, key="check_study_answer"):
            quiz["answers"].append(selected)
            st.rerun()
        return

    answer = quiz["answers"][index]
    is_correct = answer.casefold() == entry["standard"].casefold()
    status = "✓ Correct" if is_correct else "✗ Incorrect"
    feedback_class = "" if is_correct else " missed"
    response = "" if is_correct else f'<p>Your answer: {escape(answer)}</p>'
    example = entry.get("example", "").strip()
    if example:
        example = f"<p><em>{escape(example)}</em></p>"
    st.markdown(
        f'<div class="rolingo-quiz-feedback{feedback_class}" role="status"><strong>{status}</strong>'
        f'{response}<p>Standard form: <strong>{escape(entry["standard"])}</strong></p>'
        f'<p>{escape(entry["meaning"])}</p>{example}</div>',
        unsafe_allow_html=True,
    )
    if st.button(
        "Review My Answers" if index + 1 == total else "Continue",
        type="primary", key="next_study_question",
    ):
        quiz["index"] += 1
        st.rerun()


def _read_score_export(filename, accuracy_column):
    path = locate_export(filename)
    if path is None:
        return None, f"Add `{filename}` beside the app to display these results."

    try:
        frame = pd.read_csv(path)
        required = ["Model", "Input Condition", "Correct", "Total", "Incorrect", accuracy_column]
        if frame.empty or not set(required).issubset(frame.columns):
            raise ValueError("Missing score columns")

        frame = frame[required].copy()
        frame["Model"] = frame["Model"].map(
            {colab_name: label for label, (_, colab_name) in MODEL_EXPORTS.items()}
        )
        frame["Input Condition"] = frame["Input Condition"].map(CONDITIONS)
        for column in ("Correct", "Total", "Incorrect", accuracy_column):
            frame[column] = pd.to_numeric(frame[column], errors="raise")

        if (
            frame[["Model", "Input Condition"]].isna().any().any()
            or frame.duplicated(["Model", "Input Condition"]).any()
            or not frame[accuracy_column].between(0, 100).all()
            or (frame["Total"] <= 0).any()
        ):
            raise ValueError("Unexpected score values")
        return frame, None
    except (OSError, ValueError, TypeError):
        return None, f"`{filename}` could not be read. Re-export it from the matching Colab evaluation cell."


def show_grouped_model_table(frame):
    """Group result rows by model and, when available, by input condition."""
    if frame.empty:
        st.caption("No rows match the selected filters.")
        return

    condition_column = next(
        (name for name in ("Input condition", "Input Condition") if name in frame.columns),
        None,
    )
    group_columns = ["Model"]
    if condition_column:
        group_columns.append(condition_column)

    data_columns = [column for column in frame.columns if column not in group_columns]
    numeric_columns = {
        column for column in data_columns
        if pd.api.types.is_numeric_dtype(frame[column])
    }

    headers = "".join(
        f'<th scope="col">{escape(str(column))}</th>'
        for column in [*group_columns, *data_columns]
    )
    model_blocks = []

    for model, model_rows in frame.groupby("Model", sort=False, dropna=False):
        if condition_column:
            condition_groups = list(
                model_rows.groupby(condition_column, sort=False, dropna=False)
            )
            condition_order = {"Without dictionary": 0, "With dictionary": 1}
            condition_groups.sort(
                key=lambda pair: condition_order.get(str(pair[0]), 2)
            )
        else:
            condition_groups = [(None, model_rows)]

        rows = []
        for condition, condition_rows in condition_groups:
            for index, row in enumerate(
                condition_rows[data_columns].itertuples(index=False, name=None)
            ):
                cells = []

                if not rows:
                    cells.append(
                        f'<th scope="rowgroup" rowspan="{len(model_rows)}">'
                        f'{escape(str(model))}</th>'
                    )

                if condition_column and index == 0:
                    label = "—" if pd.isna(condition) else escape(str(condition))
                    cells.append(
                        f'<td rowspan="{len(condition_rows)}" style="vertical-align: top;">'
                        f'{label}</td>'
                    )

                for column, value in zip(data_columns, row, strict=True):
                    if pd.isna(value):
                        value = "—"
                    elif isinstance(value, float):
                        value = f"{value:.2f}"
                    css = ' class="result-number"' if column in numeric_columns else ""
                    cells.append(f'<td{css}>{escape(str(value))}</td>')

                rows.append(f'<tr>{"".join(cells)}</tr>')

        model_blocks.append(f'<tbody>{"".join(rows)}</tbody>')

    st.markdown(
        '<div class="rolingo-table rolingo-grouped-results" role="region" '
        'aria-label="Results grouped by model and input condition" tabindex="0">'
        f'<table><thead><tr>{headers}</tr></thead>{"".join(model_blocks)}</table></div>',
        unsafe_allow_html=True,
    )


def show_results_chart(chart):
    styled = (
        chart.configure_view(stroke=None)
        .configure_axis(
            labelColor="#334155", titleColor="#334155",
            gridColor="#E2E8F0", domain=False, labelFontSize=12,
        )
        .configure_legend(orient="top", labelColor="#334155", labelFontSize=12)
        .configure_title(color="#172D2D", anchor="start")
    )
    st.altair_chart(styled, width="stretch")


def read_analytics_export(filename, columns, numeric=()):
    path = locate_export(filename)
    if path is None:
        bundled = Path(__file__).resolve().parent / "rolingo_results" / filename
        if bundled.is_file():
            path = bundled
    if path is None:
        return None
    try:
        frame = pd.read_csv(path, keep_default_na=False)
        if frame.empty or not set(columns).issubset(frame.columns):
            raise ValueError("Missing required data")
        frame = frame[list(columns)].copy()
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        return frame
    except (OSError, ValueError, TypeError):
        st.warning(f"Could not read {filename}. Use the CSV generated by the Colab results cell.")
        return None


def render_lemma_analytics():
    st.subheader("What each model changes")
    st.caption("The baseline returns the model input unchanged. For dictionary inputs, it measures preprocessing alone.")
    columns = [
        "Model", "Input condition", "Total", "Accuracy (%)", "Copy-input accuracy (%)",
        "Gain over copy input (pp)", "Errors corrected", "Errors introduced",
    ]
    scores = read_analytics_export(LEMMA_ANALYTICS_FILE, columns, numeric=columns[2:])
    if scores is None:
        st.info(f"Add {LEMMA_ANALYTICS_FILE} to show the baseline and error counts.")
    else:
        condition = st.selectbox(
            "Input condition", scores["Input condition"].unique(),
            key="lemma_analytics_condition",
        )
        selected = scores.loc[scores["Input condition"].eq(condition)]
        show_grouped_model_table(selected)
        outcomes = ["Errors corrected", "Errors introduced"]
        chart_data = selected.melt(
            id_vars=["Model"], value_vars=outcomes, var_name="Outcome", value_name="Test instances",
        )
        chart = alt.Chart(chart_data).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Test instances:Q", title="Test instances"),
            y=alt.Y("Model:N", title=None, sort=list(MODEL_EXPORTS)),
            yOffset=alt.YOffset("Outcome:N", sort=outcomes),
            color=alt.Color("Outcome:N", title=None, scale=alt.Scale(
                domain=outcomes, range=[RESULT_TEAL, RESULT_RUST],
            )),
            tooltip=["Model:N", "Outcome:N", "Test instances:Q"],
        ).properties(height=230)
        show_results_chart(chart)

    st.markdown("#### Example predictions")
    examples = read_analytics_export(LEMMA_EXAMPLES_FILE, [
        "Model", "Input condition", "word", "model_input", "expected_lemma", "predicted_lemma", "Outcome",
    ])
    if examples is None:
        st.caption(f"Add {LEMMA_EXAMPLES_FILE} to show examples from the test set.")
    else:
        outcomes = ["All outcomes", *examples["Outcome"].drop_duplicates().tolist()]
        outcome = st.selectbox("Filter example outcomes", outcomes, key="lemma_example_outcome")
        if outcome != "All outcomes":
            examples = examples.loc[examples["Outcome"].eq(outcome)]
        show_grouped_model_table(examples.rename(columns={
            "word": "Original word", "model_input": "Model input",
            "expected_lemma": "Expected lemma", "predicted_lemma": "Predicted lemma",
        }))


def _render_accuracy_chart(scores, accuracy_column, title):
    chart = alt.Chart(scores).mark_bar(
        cornerRadiusTopLeft=4, cornerRadiusTopRight=4
    ).encode(
        x=alt.X(
            "Model:N", title=None, sort=list(MODEL_EXPORTS),
            axis=alt.Axis(labelAngle=0, labelLimit=190),
        ),
        xOffset=alt.XOffset("Input Condition:N", sort=list(CONDITIONS.values())),
        y=alt.Y(
            f"{accuracy_column}:Q", title="Exact-match accuracy (%)",
            scale=alt.Scale(domain=[0, 100]),
        ),
        color=alt.Color(
            "Input Condition:N", title=None,
            scale=alt.Scale(domain=list(CONDITIONS.values()), range=CONDITION_COLOURS),
        ),
        tooltip=[
            "Model:N", "Input Condition:N", f"{accuracy_column}:Q",
            "Correct:Q", "Incorrect:Q", "Total:Q",
        ],
    ).properties(title=title, height=270)
    show_results_chart(chart)


def _render_model_score_section(title, filename, accuracy_column, note=None):
    st.markdown(f"### {title}")
    if note:
        st.caption(note)
    scores, error = _read_score_export(filename, accuracy_column)
    if error:
        st.info(error)
        return

    _render_accuracy_chart(scores, accuracy_column, title)
    summary = scores.pivot(
        index="Model", columns="Input Condition", values=accuracy_column
    ).reindex(columns=list(CONDITIONS.values()))
    if len(CONDITIONS) == 2:
        summary["Change (percentage points)"] = (
            summary[CONDITIONS["With Dictionary Preprocessing"]]
            - summary[CONDITIONS["Without Dictionary Preprocessing"]]
        ).round(2)
    summary.columns.name = None
    st.dataframe(summary.reset_index(), hide_index=True, width="stretch")
    with st.expander("Correct, incorrect and total predictions"):
        show_grouped_model_table(scores)


DEFAULT_UNSEEN_GROUP_RESULTS = pd.DataFrame([
    {"Model": "Model 1 — Character N-gram + Logistic Regression", "Test group": "Seen in training", "Correct": 179, "Total": 231, "Accuracy (%)": 77.49},
    {"Model": "Model 1 — Character N-gram + Logistic Regression", "Test group": "Unseen in training", "Correct": 10, "Total": 90, "Accuracy (%)": 11.11},
    {"Model": "Model 1 — Character N-gram + Logistic Regression", "Test group": "Unseen and needs a change", "Correct": 3, "Total": 33, "Accuracy (%)": 9.09},
    {"Model": "Model 2 — Character-Level LSTM Encoder-Decoder", "Test group": "Seen in training", "Correct": 140, "Total": 231, "Accuracy (%)": 60.61},
    {"Model": "Model 2 — Character-Level LSTM Encoder-Decoder", "Test group": "Unseen in training", "Correct": 44, "Total": 90, "Accuracy (%)": 48.89},
    {"Model": "Model 2 — Character-Level LSTM Encoder-Decoder", "Test group": "Unseen and needs a change", "Correct": 3, "Total": 33, "Accuracy (%)": 9.09},
    {"Model": "Model 3 — Character N-gram + Linear SVM", "Test group": "Seen in training", "Correct": 211, "Total": 231, "Accuracy (%)": 91.34},
    {"Model": "Model 3 — Character N-gram + Linear SVM", "Test group": "Unseen in training", "Correct": 13, "Total": 90, "Accuracy (%)": 14.44},
    {"Model": "Model 3 — Character N-gram + Linear SVM", "Test group": "Unseen and needs a change", "Correct": 5, "Total": 33, "Accuracy (%)": 15.15},
])


def _read_unseen_group_results():
    columns = ["Model", "Test group", "Correct", "Total", "Accuracy (%)"]
    analytics = read_analytics_export(GENERALISATION_FILE, columns, numeric=["Correct", "Total"])
    if analytics is not None:
        analytics["Accuracy (%)"] = pd.to_numeric(analytics["Accuracy (%)"], errors="coerce")
        return analytics, False
    path = locate_export(UNSEEN_GROUP_FILE)
    if path is None:
        return DEFAULT_UNSEEN_GROUP_RESULTS.copy(), True
    try:
        frame = pd.read_csv(path)
        required = {"Model", "Test group", "Correct", "Total", "Accuracy (%)"}
        if not required.issubset(frame.columns):
            raise ValueError("Missing group metrics")
        frame = frame[list(required)].copy()
        for column in ("Correct", "Total", "Accuracy (%)"):
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        return frame, False
    except (OSError, ValueError, TypeError):
        return DEFAULT_UNSEEN_GROUP_RESULTS.copy(), True


def _render_unseen_group_results():
    st.markdown("### Results by training-word exposure")
    groups, using_saved_snapshot = _read_unseen_group_results()
    if using_saved_snapshot:
        st.caption("Showing the latest recorded Stage 7.3 results embedded in this app. Replace them with the CSV export after rerunning the analysis.")
    st.caption("Raw-input test results. The two unseen subgroups are included in the ‘Unseen in training’ total.")
    short_names = {full: short for short, (_, full) in MODEL_EXPORTS.items()}
    groups["Model"] = groups["Model"].replace(short_names)
    group_order = [
        "Seen in training", "Unseen in training",
        "Unseen and needs a change", "Unseen and needs no change",
    ]

    chart = alt.Chart(groups).mark_bar(
        cornerRadiusTopLeft=3, cornerRadiusTopRight=3
    ).encode(
        y=alt.Y("Test group:N", title=None, sort=group_order, axis=alt.Axis(labelLimit=240)),
        yOffset=alt.YOffset("Model:N", sort=list(MODEL_EXPORTS)),
        x=alt.X("Accuracy (%):Q", title="Exact-match accuracy (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Model:N", title=None, scale=alt.Scale(
            domain=list(MODEL_EXPORTS), range=MODEL_COLOURS,
        )),
        tooltip=["Model:N", "Test group:N", "Accuracy (%):Q", "Correct:Q", "Total:Q"],
    ).properties(height=300)
    show_results_chart(chart)
    show_grouped_model_table(groups)


def _render_recommender_results():
    st.markdown("### Next-word recommender")
    path = locate_export(RECOMMENDER_METRICS_FILE)
    if path is None:
        st.info(f"Add `{RECOMMENDER_METRICS_FILE}` beside the app to display the Streamlit recommender results.")
        return

    try:
        metrics = pd.read_csv(path)
        required = {"Evaluated positions", "Top-1 accuracy (%)", "Top-3 accuracy (%)"}
        if metrics.empty or not required.issubset(metrics.columns):
            raise ValueError("Missing recommender metrics")
        row = metrics.iloc[0]
        positions = int(row["Evaluated positions"])
        top1 = float(row["Top-1 accuracy (%)"])
        top3 = float(row["Top-3 accuracy (%)"])
        if positions <= 0 or not (0 <= top1 <= 100 and 0 <= top3 <= 100):
            raise ValueError("Invalid recommender metrics")
    except (OSError, ValueError, TypeError):
        st.error(f"`{RECOMMENDER_METRICS_FILE}` could not be read. Re-export it from Colab Stage 8.2.")
        return

    left, right = st.columns(2)
    left.metric("Top-1 accuracy", f"{top1:.2f}%")
    right.metric("Top-3 accuracy", f"{top3:.2f}%")
    st.caption(f"Evaluated at {positions:,} next-word positions. Top-3 is correct when the actual next word appears among the three suggestions.")
    columns = ["Method", "Evaluated positions", "Coverage (%)", "Top-1 accuracy (%)", "Top-3 accuracy (%)"]
    comparison = read_analytics_export(RECOMMENDER_BASELINE_FILE, columns, numeric=columns[1:])
    measures = ["Top-1 accuracy (%)", "Top-3 accuracy (%)"]
    if comparison is None:
        comparison = metrics[measures].head(1).copy()
        comparison["Method"] = "Streamlit recommender"
        st.caption(f"Add {RECOMMENDER_BASELINE_FILE} for the no-context comparison.")
    else:
        st.caption("The no-context baseline uses the same fallback suggestions for every evaluated position.")
        st.dataframe(comparison, hide_index=True, width="stretch")

    methods = ["Streamlit recommender", "No-context baseline"]
    chart_data = comparison.melt(id_vars="Method", value_vars=measures, var_name="Metric", value_name="Accuracy (%)")
    chart = alt.Chart(chart_data).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Metric:N", title=None, sort=measures, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Method:N", sort=methods),
        y=alt.Y("Accuracy (%):Q", title="Accuracy (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Method:N", title=None, scale=alt.Scale(
            domain=methods, range=[RESULT_TEAL, RESULT_SLATE],
        )),
        tooltip=["Method:N", "Metric:N", "Accuracy (%):Q"],
    ).properties(height=230)
    show_results_chart(chart)

    st.markdown("#### Actual predictions")
    examples = read_analytics_export(RECOMMENDER_EXAMPLES_FILE, [
        "context", "actual_next_word", "suggestions", "Top-3 hit",
    ])
    if examples is None:
        st.caption(f"Add {RECOMMENDER_EXAMPLES_FILE} to show hits and misses.")
    else:
        examples["Top-3 hit"] = examples["Top-3 hit"].astype(str).str.casefold().map({
            "true": "Hit", "false": "Miss", "1": "Hit", "0": "Miss",
        }).fillna("Unknown")
        st.dataframe(examples.rename(columns={
            "context": "Input context", "actual_next_word": "Actual next word",
            "suggestions": "Suggested words", "Top-3 hit": "Result",
        }), hide_index=True, width="stretch")


def _render_extended_metrics():
    st.markdown("### Precision, recall and F1")
    path = locate_export(EXTENDED_METRICS_FILE)
    try:
        if path is not None:
            metrics = pd.read_csv(path)
        else:
            predictions_path = locate_export(TEST_PREDICTIONS_FILE)
            if predictions_path is None:
                st.info(
                    f"Add `{TEST_PREDICTIONS_FILE}` beside the app. Stage 7.2 exports it; "
                    f"the app will calculate Precision, Recall and F1 from its predictions."
                )
                return

            from sklearn.metrics import accuracy_score, precision_recall_fscore_support

            predictions = pd.read_csv(predictions_path, dtype=str, keep_default_na=False)
            prediction_columns = {
                "model", "input_condition", "expected_lemma", "predicted_lemma"
            }
            if not prediction_columns.issubset(predictions.columns):
                raise ValueError("Stage 7.2 prediction file is missing required columns")

            rows = []
            for (model_name, condition), group in predictions.groupby(
                ["model", "input_condition"], sort=False
            ):
                actual = group["expected_lemma"].astype(str).str.strip().str.casefold()
                predicted = group["predicted_lemma"].astype(str).str.strip().str.casefold()
                macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
                    actual, predicted, average="macro", zero_division=0
                )
                weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
                    actual, predicted, average="weighted", zero_division=0
                )
                rows.append({
                    "Model": model_name,
                    "Input Condition": condition,
                    "Total": len(group),
                    "Accuracy (%)": 100 * accuracy_score(actual, predicted),
                    "Macro Precision (%)": 100 * macro_p,
                    "Macro Recall (%)": 100 * macro_r,
                    "Macro F1 (%)": 100 * macro_f1,
                    "Weighted Precision (%)": 100 * weighted_p,
                    "Weighted Recall (%)": 100 * weighted_r,
                    "Weighted F1 (%)": 100 * weighted_f1,
                })
            metrics = pd.DataFrame(rows)

        score_columns = [
            "Accuracy (%)",
            "Macro Precision (%)", "Macro Recall (%)", "Macro F1 (%)",
            "Weighted Precision (%)", "Weighted Recall (%)", "Weighted F1 (%)",
        ]
        required = {"Model", "Input Condition", "Total", *score_columns}
        if metrics.empty or not required.issubset(metrics.columns):
            raise ValueError("Missing extended metric columns")

        metrics = metrics[["Model", "Input Condition", "Total", *score_columns]].copy()
        metrics["Model"] = metrics["Model"].map(
            {colab_name: label for label, (_, colab_name) in MODEL_EXPORTS.items()}
        )
        metrics["Input Condition"] = metrics["Input Condition"].map(CONDITIONS)
        for column in ["Total", *score_columns]:
            metrics[column] = pd.to_numeric(metrics[column], errors="raise")
        if (
            metrics[["Model", "Input Condition"]].isna().any().any()
            or metrics.duplicated(["Model", "Input Condition"]).any()
            or (metrics["Total"] <= 0).any()
            or not metrics[score_columns].apply(lambda col: col.between(0, 100)).all().all()
        ):
            raise ValueError("Unexpected extended metric values")
    except (OSError, ValueError, TypeError):
        st.error(
            f"Could not read `{EXTENDED_METRICS_FILE}` or calculate metrics from "
            f"`{TEST_PREDICTIONS_FILE}`. Re-export the Stage 7.2 predictions."
        )
        return

    st.caption(
        "Macro scores give each lemma equal weight. Weighted scores account for how often each lemma occurs."
    )
    condition = st.selectbox(
        "Input condition", list(CONDITIONS.values()), key="extended_metrics_condition",
    )
    chart_metrics = metrics.loc[metrics["Input Condition"].eq(condition)]
    average_tabs = st.tabs(["Macro average", "Weighted average"])
    for average, tab in zip(("Macro", "Weighted"), average_tabs, strict=True):
        with tab:
            value_columns = [f"{average} {measure} (%)" for measure in ("Precision", "Recall", "F1")]
            long_scores = chart_metrics.melt(
                id_vars=["Model", "Input Condition"],
                value_vars=value_columns,
                var_name="Metric",
                value_name="Score (%)",
            )
            long_scores["Metric"] = long_scores["Metric"].str.replace(
                f"{average} ", "", regex=False
            ).str.replace(" (%)", "", regex=False)
            chart = alt.Chart(long_scores).mark_bar(
                cornerRadiusTopLeft=3, cornerRadiusTopRight=3
            ).encode(
                x=alt.X("Metric:N", title=None, sort=["Precision", "Recall", "F1"]),
                xOffset=alt.XOffset("Model:N", sort=list(MODEL_EXPORTS)),
                y=alt.Y("Score (%):Q", title=f"{average} score (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "Model:N", title=None,
                    scale=alt.Scale(domain=list(MODEL_EXPORTS), range=MODEL_COLOURS),
                ),
                tooltip=["Model:N", "Input Condition:N", "Metric:N", "Score (%):Q"],
            ).properties(height=280)
            show_results_chart(chart)

    with st.expander("View all extended metrics"):
        show_grouped_model_table(metrics)


def _render_learner_coverage(assets):
    st.markdown("### Learner vocabulary and quiz coverage")
    entries = learner_entries(assets)
    quiz_count = len(quiz_entries_by_standard(entries))
    left, right = st.columns(2)
    left.metric("Reviewed learner entries", f"{len(entries):,}")
    right.metric("Distinct quiz answer forms", f"{quiz_count:,}")
    st.caption(
        "The learner uses reviewed entries with meanings and example sentences. "
        "Quiz answers use distinct standard forms from those entries."
    )
    if entries:
        sample = pd.DataFrame([
            {
                "Rojak word": row["word"],
                "Standard form": row["standard"],
                "Lemma": row["lemma"],
                "Meaning": row["meaning"],
            }
            for row in list(entries.values())[:10]
        ])
        with st.expander("Preview reviewed vocabulary"):
            st.dataframe(sample, hide_index=True, width="stretch")
    else:
        st.info(f"Add the reviewed learner vocabulary in `{ASSET_FILE}` to display its coverage.")


def render_results(assets):
    st.markdown(
        """
        <div class="rolingo-hero results">
            <h1>Results dashboard</h1>
            <p>Start with overall scores, then see what the models corrected and where they struggled.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    panels = (
        "Model accuracy",
        "Precision, recall & F1",
        "Baseline & errors",
        "Unseen words",
        "Next-word recommender",
        "Learner & quiz coverage",
    )
    if st.session_state.get("rolingo_active_results_panel") not in panels:
        st.session_state["rolingo_active_results_panel"] = panels[0]

    menu, content = st.columns([1, 3], gap="large")
    with menu:
        with st.container(key="results_navigation"):
            st.markdown("**Evaluation sections**")
            for index, panel in enumerate(panels):
                st.button(
                    panel,
                    key=f"results_navigation_{index}",
                    width="stretch",
                    type="primary" if st.session_state["rolingo_active_results_panel"] == panel else "secondary",
                    on_click=select_navigation,
                    args=("rolingo_active_results_panel", panel),
                )

    with content:
        st.caption("Offline Colab results for the annotated samples and held-out next-word positions.")
        panel = st.session_state["rolingo_active_results_panel"]
        page_index = panels.index(panel)
        st.caption(f"Section {page_index + 1} of {len(panels)}")
        if panel == "Model accuracy":
            with st.container(border=True):
                _render_model_score_section(
                    "Held-out test comparison",
                    TEST_COMPARISON_FILE,
                    "Accuracy (%)",
                    "321 manually labelled examples. Predictions and errors were reviewed during development.",
                )
            with st.container(border=True):
                _render_model_score_section(
                    "Development validation comparison",
                    COMPARISON_FILE,
                    "Lemmatisation Accuracy (%)",
                    "321 manually labelled validation examples; compares original and dictionary-normalised inputs.",
                )
        elif panel == "Precision, recall & F1":
            with st.container(border=True):
                _render_extended_metrics()
        elif panel == "Baseline & errors":
            with st.container(border=True):
                render_lemma_analytics()
        elif panel == "Unseen words":
            with st.container(border=True):
                _render_unseen_group_results()
        elif panel == "Next-word recommender":
            with st.container(border=True):
                _render_recommender_results()
        else:
            with st.container(border=True):
                _render_learner_coverage(assets)

        previous, following = st.columns(2)
        if page_index > 0:
            previous.button(
                f"← {panels[page_index - 1]}", key="previous_result",
                width="stretch", on_click=select_navigation,
                args=("rolingo_active_results_panel", panels[page_index - 1]),
            )
        if page_index < len(panels) - 1:
            following.button(
                f"{panels[page_index + 1]} →", key="next_result",
                type="primary", width="stretch", on_click=select_navigation,
                args=("rolingo_active_results_panel", panels[page_index + 1]),
            )


def retain_case(source: str, replacement: str) -> str:
    if source.isupper() and len(source) > 1:
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def reviewed_tokens(matches, assets):
    entries = learner_entries(assets)
    dictionary = reviewed_spellings(assets)
    forms = []
    lemmas = []
    for match in matches:
        token = match.group()
        word = token.casefold()
        entry = entries.get(word, {})
        form = dictionary.get(word) or entry.get("standard") or token
        forms.append(form)
        lemmas.append(entry.get("lemma"))
    return forms, lemmas


def highlight_prediction(token, prediction, reviewed, lemma):
    prediction_key = prediction.casefold()
    if prediction_key == token.casefold():
        return "unchanged"
    if prediction_key == reviewed.casefold() or (lemma and prediction_key == lemma.casefold()):
        return "reviewed"
    return "unverified"


def sentence_markup(text, matches, words, statuses=None):
    chunks = []
    offset = 0
    for index, (match, word) in enumerate(zip(matches, words, strict=True)):
        chunks.append(escape(text[offset:match.start()]))
        rendered = escape(retain_case(match.group(), word))
        status = statuses[index] if statuses is not None else (
            "reviewed" if word.casefold() != match.group().casefold() else "unchanged"
        )
        if status != "unchanged":
            title = "Unverified model change" if status == "unverified" else "Matches preprocessing or a reviewed form"
            rendered = f'<mark class="rolingo-{status}" title="{title}">{rendered}</mark>'
        chunks.append(rendered)
        offset = match.end()
    chunks.append(escape(text[offset:]))
    return "".join(chunks)


@st.cache_resource(show_spinner=False)
def get_full_normaliser(path: str, modified_at: int):
    from rolingo_preprocessing import load_colab_normaliser

    return load_colab_normaliser(path)


def render_predictions(text, results, assets, condition):
    matches = list(TOKEN_PATTERN.finditer(text))
    tokens = results["Original word"]
    _, lemmas = reviewed_tokens(matches, assets)
    forms = results["Normalised input"]
    wording_label = condition

    model_labels = [label for label in MODEL_EXPORTS if label in results]
    model_statuses = {
        label: [
            highlight_prediction(token, prediction, form, lemma)
            for token, prediction, form, lemma in zip(tokens, results[label], forms, lemmas, strict=True)
        ]
        for label in model_labels
    }

    st.subheader("Full sentence")
    st.markdown(
        f'<div class="rolingo-sentence-grid">'
        f'<section class="rolingo-sentence"><div class="rolingo-kicker">Original text</div>'
        f'<p dir="auto">{escape(text)}</p></section>'
        f'<section class="rolingo-sentence safe"><div class="rolingo-kicker">{wording_label}</div>'
        f'<p dir="auto">{sentence_markup(text, matches, forms)}</p></section></div>',
        unsafe_allow_html=True,
    )
    st.caption("This display preserves the original punctuation. The model output below shows predicted lemmas.")
    st.markdown(
        '<div class="rolingo-highlight-key">'
        '<span><mark class="rolingo-reviewed">Green</mark> Matches the normalisation output or a reviewed lemma.</span>'
        '<span><mark class="rolingo-unverified">Yellow</mark> Model changed the word without a matching reference; check it.</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Prediction results")
    st.markdown('<p class="rolingo-nav-caption">Open a model tab to view its output, or use Comparison to review all models together.</p>', unsafe_allow_html=True)
    result_tabs = st.tabs(["Comparison", *model_labels])
    with result_tabs[0]:
        st.markdown("### Word-by-word comparison")
        columns = {"Original word": tokens}
        if "Normalised input" in results:
            columns["Normalised input"] = results["Normalised input"]
        columns.update({label: results[label] for label in model_labels})
        header = "".join(f'<th scope="col">{escape(label)}</th>' for label in columns)
        rows = []
        for index, row in enumerate(zip(*columns.values(), strict=True)):
            cells = [f'<th scope="row">{escape(row[0])}</th>']
            for label, value in zip(list(columns)[1:], row[1:], strict=True):
                status = model_statuses[label][index] if label in model_statuses else "unchanged"
                title = ' title="Unverified model change"' if status == "unverified" else ""
                cells.append(f'<td><span class="rolingo-{status}"{title}>{escape(value) if value else "—"}</span></td>')
            rows.append("<tr>" + "".join(cells) + "</tr>")
        st.markdown(
            '<div class="rolingo-table" tabindex="0" role="region" aria-label="Word-by-word comparison">'
            f'<table><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download comparison", pd.DataFrame(columns).to_csv(index=False), "rolingo_predictions.csv",
            "text/csv", icon=":material/download:",
        )
    for tab, model in zip(result_tabs[1:], model_labels, strict=True):
        with tab:
            st.markdown(f"### {escape(model)}")
            st.markdown(
                f'<section class="rolingo-sentence model"><div class="rolingo-kicker">Predicted sentence</div>'
                f'<p dir="auto">{sentence_markup(text, matches, results[model], model_statuses[model])}</p></section>',
                unsafe_allow_html=True,
            )
            if "unverified" in model_statuses[model]:
                st.caption("Amber marks a model change without a matching reviewed entry.")
            st.dataframe(
                pd.DataFrame({"Original word": tokens, "Predicted lemma": results[model]}),
                hide_index=True, width="stretch",
            )


def render_lemmatize(assets):
    st.markdown(
        """
        <div class="rolingo-hero">
            <h1>Lemmatize</h1>
            <p>Enter a Rojak word or sentence and compare the predicted base forms.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "lemma_input" not in st.session_state:
        st.session_state["lemma_input"] = st.session_state.get("lemma_draft", "")

    st.button("Try an example", icon=":material/lightbulb:", key="lemma_example", on_click=set_example, args=("lemma",))
    render_inline_ghost_editor(st.session_state["lemma_input"], assets.get("recommendations", {}))

    st.markdown(
        '<style>div[data-testid="stTextArea"]:has(textarea[aria-label="rojak_sync_bridge"]) { display: none !important; }</style>',
        unsafe_allow_html=True,
    )
    entered = st.text_area(
        "rojak_sync_bridge",
        key="lemma_input",
        label_visibility="collapsed",
        on_change=remember_input,
        args=("lemma",),
    )
    render_recommendations(entered, assets)

    selected = st.multiselect("Models", list(MODEL_EXPORTS), default=list(MODEL_EXPORTS))
    resource = locate_export(PREPROCESSING_FILE)
    conditions = ["With dictionary", "Without dictionary"]
    if resource is not None:
        conditions.append("Full normalisation")
    condition = st.selectbox("Model input", conditions, key="lemma_input_condition")
    st.caption(
        "Full normalisation is an extra live mode."
        if condition == "Full normalisation"
        else "This input mode matches the corresponding offline benchmark."
    )

    if st.button("Lemmatize text", type="primary", icon=":material/auto_fix_high:"):
        st.session_state.pop("lemma_results", None)
        matches = list(TOKEN_PATTERN.finditer(entered))
        tokens = [match.group() for match in matches]
        if not tokens:
            st.warning("Enter at least one word to lemmatize.")
        elif not selected:
            st.warning("Choose at least one model.")
        else:
            with st.spinner("Finding base forms…"):
                try:
                    if condition == "Full normalisation":
                        normalise = get_full_normaliser(str(resource), resource.stat().st_mtime_ns)
                        forms = [normalise(token)["normalised_word"] or token for token in tokens]
                    elif condition == "With dictionary":
                        dictionary = reviewed_spellings(assets)
                        forms = [dictionary.get(token.casefold(), token) for token in tokens]
                    else:
                        forms = tokens
                except (ImportError, OSError, ValueError, TypeError, KeyError):
                    st.error("Full normalisation could not run. Check the preprocessing export and its dependencies.")
                    return

                words = [form.strip().casefold() for form in forms]
                results = {"Original word": tokens, "Normalised input": words}
                for label in selected:
                    path = locate_model_export(label)
                    if path is None:
                        st.info(f"Upload {MODEL_EXPORTS[label][0]} beside the app to enable {label}.")
                        continue
                    try:
                        results[label] = predict_model(label, words, path)
                    except ImportError:
                        st.error(f"{label} needs its Python dependencies. Check requirements.txt.")
                    except (OSError, ValueError, TypeError, EOFError, RuntimeError, KeyError, UnpicklingError):
                        st.error(f"{label} could not run. Check that its Colab export and package versions match.")

                st.session_state["lemma_results"] = results
                st.session_state["lemma_result_input"] = (entered, selected, condition)

    if st.session_state.get("lemma_result_input") == (entered, selected, condition):
        render_predictions(entered, st.session_state["lemma_results"], assets, condition)


def render_learner(assets):
    entries = learner_entries(assets)
    view = st.session_state.setdefault("rolingo_learner_view", "Word lookup")
    st.markdown(
        """
        <section class="rolingo-hero learner">
            <h1>Learn Rojak</h1>
            <p>Explore words from everyday messages, then practise the ones you want to remember.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="study_navigation"):
        lookup, quiz = st.columns(2)
        for column, mode, title in (
            (lookup, "Word lookup", "Look Up Words"), (quiz, "Quiz", "Practice")
        ):
            column.button(
                title, key=f"study_view_{mode}", width="stretch",
                type="primary" if view == mode else "secondary",
                on_click=select_navigation, args=("rolingo_learner_view", mode),
            )

    if view == "Word lookup":
        show_vocabulary(entries, assets)
    else:
        render_quiz(entries)


def select_navigation(state_key, selection):
    st.session_state[state_key] = selection


def open_home_tool(page, learning_mode=None):
    select_navigation("rolingo_active_page", page)
    if learning_mode is not None:
        select_navigation("rolingo_learner_view", learning_mode)


def render_home():
    st.markdown(
        """
        <section class="rolingo-tool-intro">
            <h1>Understand and practise Malaysian Rojak</h1>
            <p>Explore everyday words, see how they change, and practise what you learn.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    cards = (
        ("Lemmatize", None, "home_card_lemma", ":material/text_fields:", "Lemmatize Text",
         "Find base forms and get next-word suggestions."),
        ("Learner", "Word lookup", "home_card_vocabulary", ":material/menu_book:", "Look Up Words",
         "Explore meanings, standard forms, and examples."),
        ("Learner", "Quiz", "home_card_quiz", ":material/quiz:", "Take a Quiz",
         "Practise five words in a quick flashcard round."),
        ("Results", None, "home_card_results", ":material/bar_chart:", "Model Results",
         "Compare accuracy, precision, recall, and F1."),
    )
    with st.container(key="home_cards"):
        columns = st.columns(len(cards))
        for column, card in zip(columns, cards, strict=True):
            page, learning_mode, key, icon, title, description = card
            column.button(
                f"**{title}**  \n{description}",
                icon=icon,
                key=key,
                width="stretch",
                on_click=open_home_tool,
                args=(page, learning_mode),
            )


st.set_page_config(page_title="Rolingo", page_icon="🌱", layout="wide")
st.markdown(PAGE_STYLE, unsafe_allow_html=True)

if "rolingo_active_page" not in st.session_state:
    st.session_state["rolingo_active_page"] = "Home"

navigation = (
    ("Home", "Home"),
    ("Lemmatize", "Lemmatize"),
    ("Learner", "Learn"),
    ("Results", "Model Results"),
)
with st.container(key="main_navigation"):
    brand, *columns = st.columns([1.55, 1, 1, 1, 1.25], gap="small")
    brand.markdown(
        '<div class="rolingo-brand"><span class="rolingo-mark" aria-hidden="true">R</span> Rolingo</div>',
        unsafe_allow_html=True,
    )
    for column, (page_name, label) in zip(columns, navigation, strict=True):
        column.button(
            label,
            key=f"nav_{page_name.lower()}",
            type="primary" if st.session_state["rolingo_active_page"] == page_name else "secondary",
            width="stretch",
            on_click=select_navigation,
            args=("rolingo_active_page", page_name),
        )

page = st.session_state["rolingo_active_page"]
if page == "Home":
    render_home()
elif page == "Lemmatize":
    render_lemmatize(project_assets())
elif page == "Learner":
    with st.container(key="rolingo_study"):
        render_learner(project_assets())
else:
    render_results(project_assets())
