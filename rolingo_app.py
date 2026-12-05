"""Rolingo Streamlit interface.

Run with: streamlit run rolingo_app.py
Place the model and validation exports from Colab Stage 6.6 next to this file.
"""

import json
import re
from pathlib import Path
from pickle import UnpicklingError

import altair as alt
import joblib
import pandas as pd
import streamlit as st


LSTM_LABEL = "Character LSTM"
MODEL_EXPORTS = {
    "Logistic Regression": (
        "stage6_model1_char_ngram_logistic.joblib",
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
COMPARISON_FILE = "stage6_6_three_model_dictionary_ablation_long.csv"
CONDITIONS = {
    "Without Dictionary Preprocessing": "Without dictionary",
    "With Dictionary Preprocessing": "With dictionary",
}
# Same token pattern as tokenize_raw in the notebook.
TOKEN_PATTERN = re.compile(r"\d+(?:[.,]\d+)+|[^\W_]+(?:[-'’][^\W_]+)*", re.UNICODE)
EXAMPLE = "Jange lupe bawok payung kalau hujo."
PAGE_STYLE = """
<style>
.stApp { background: #f7faf8; color: #182d25; }
[data-testid="stHeader"] { background: #f7faf8; }
[data-testid="stAppViewContainer"] .block-container { max-width: 870px; padding: 3rem 1.4rem 4rem; }
.rolingo-brand {
    display: flex; align-items: center; gap: .65rem; margin: 0 0 .65rem;
    color: #182d25; font-size: 1.45rem; font-weight: 800; letter-spacing: -.035em;
}
.rolingo-mark {
    display: inline-grid; place-items: center; width: 2.25rem; height: 2.25rem;
    border-radius: .75rem; background: #205f48; color: #fff;
    font-size: 1.15rem; transform: rotate(-7deg);
}
.rolingo-hero {
    position: relative; overflow: hidden; isolation: isolate;
    background: #dbf2e6; color: #182d25; border-radius: 1.4rem;
    padding: clamp(1.4rem, 5vw, 2.6rem); margin: .2rem 0 .65rem;
    animation: rolingo-appear .25s ease-out both;
}
.rolingo-hero.learner { background: #ffede6; }
.rolingo-hero::after {
    content: ""; position: absolute; z-index: -1; width: 9rem; height: 9rem;
    right: -1rem; top: -2rem; border: 1.3rem solid #aedbc6; border-radius: 50%;
}
.rolingo-hero.learner::after { border-color: #facbbc; }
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
@keyframes rolingo-appear { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: translateY(0); } }
@media (prefers-reduced-motion: reduce) {
    .rolingo-hero { animation: none; }
    .stButton button { transition: none; }
}
</style>
"""


def locate_export(filename: str):
    paths = (Path(__file__).resolve().parent / filename, Path("/content") / filename)
    return next((path for path in paths if path.is_file()), None)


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
    return [
        apply_edit_action(word, action)
        for word, action in zip(words, model.predict(words), strict=True)
    ]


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


def set_example(page: str):
    st.session_state[f"{page}_input"] = EXAMPLE
    st.session_state[f"{page}_draft"] = EXAMPLE


def remember_input(page: str):
    st.session_state[f"{page}_draft"] = st.session_state[f"{page}_input"]


def text_input(page: str, label: str, placeholder: str):
    # Widget state is removed when its page is hidden. Keep a separate draft.
    widget_key = f"{page}_input"
    if widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state.get(f"{page}_draft", "")

    st.button("Try an example", key=f"{page}_example", on_click=set_example, args=(page,))
    return st.text_area(
        label,
        key=widget_key,
        placeholder=placeholder,
        height=132,
        max_chars=2000,
        on_change=remember_input,
        args=(page,),
    )


def render_validation():
    st.subheader("Model accuracy comparison")
    st.caption(
        "Colab Stage 6.6.5 · Manually labelled validation examples · "
        "Exact matches with and without dictionary preprocessing"
    )

    path = locate_export(COMPARISON_FILE)
    if path is None:
        st.info(f"Add the Colab validation export `{COMPARISON_FILE}` to show the comparison.")
        return

    try:
        scores = pd.read_csv(path)
        required = ["Model", "Input Condition", "Correct", "Total", "Incorrect", "Lemmatisation Accuracy (%)"]
        if scores.empty or not set(required).issubset(scores.columns):
            raise ValueError("Missing validation data")

        scores = scores[required].copy()
        scores["Model"] = scores["Model"].map(
            {colab_name: label for label, (_, colab_name) in MODEL_EXPORTS.items()}
        )
        scores["Input Condition"] = scores["Input Condition"].map(CONDITIONS)
        scores["Lemmatisation Accuracy (%)"] = pd.to_numeric(scores["Lemmatisation Accuracy (%)"])
        if (
            scores[["Model", "Input Condition"]].isna().any().any()
            or scores.duplicated(["Model", "Input Condition"]).any()
            or not scores["Lemmatisation Accuracy (%)"].between(0, 100).all()
        ):
            raise ValueError("Unexpected validation data")
    except (OSError, ValueError, TypeError):
        st.error("The validation export could not be read. Use the long CSV saved by Stage 6.6.5.")
        return

    metrics = (
        scores.pivot(index="Model", columns="Input Condition", values="Lemmatisation Accuracy (%)")
        .reindex(columns=list(CONDITIONS.values()))
        .reindex([label for label in MODEL_EXPORTS if label in set(scores["Model"])])
    )
    metrics["Change (percentage points)"] = (metrics.iloc[:, 1] - metrics.iloc[:, 0]).round(2)
    metrics.columns.name = None

    chart = alt.Chart(scores).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Model:N", title=None, sort=list(MODEL_EXPORTS), axis=alt.Axis(labelAngle=0, labelLimit=190)),
        xOffset=alt.XOffset("Input Condition:N", sort=list(CONDITIONS.values())),
        y=alt.Y("Lemmatisation Accuracy (%):Q", title="Validation accuracy (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color(
            "Input Condition:N",
            title=None,
            scale=alt.Scale(domain=list(CONDITIONS.values()), range=["#326c95", "#31826a"]),
        ),
        tooltip=[
            "Model:N", "Input Condition:N", "Lemmatisation Accuracy (%):Q",
            "Correct:Q", "Incorrect:Q", "Total:Q",
        ],
    ).properties(height=265)
    st.altair_chart(chart, width="stretch")
    st.dataframe(metrics.reset_index(), hide_index=True, width="stretch")
    with st.expander("Correct, incorrect and total predictions"):
        st.dataframe(scores, hide_index=True, width="stretch")


def render_lemmatize():
    st.markdown(
        """
        <div class="rolingo-hero">
            <h1>Lemmatize</h1>
            <p>Enter a Rojak word or sentence and compare the predicted base forms.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    entered = text_input("lemma", "Rojak text", "Type or paste a word, phrase or sentence…")
    selected = st.multiselect("Models", list(MODEL_EXPORTS), default=list(MODEL_EXPORTS))
    st.caption("Live predictions use the original word forms without dictionary preprocessing.")

    if st.button("Lemmatize text", type="primary"):
        st.session_state.pop("lemma_results", None)
        tokens = TOKEN_PATTERN.findall(entered)
        if not tokens:
            st.warning("Enter at least one word to lemmatize.")
        elif not selected:
            st.warning("Choose at least one model.")
        else:
            results = {"Original word": tokens}
            words = [token.casefold() for token in tokens]
            with st.spinner("Finding base forms…"):
                for label in selected:
                    filename = MODEL_EXPORTS[label][0]
                    path = locate_export(filename)
                    if path is None:
                        st.info(f"Add `{filename}` to enable {label}.")
                        continue
                    try:
                        results[label] = predict_model(label, words, path)
                    except ImportError:
                        st.error(f"{label} needs its Python dependencies. Check the project's requirements.txt.")
                    except (OSError, ValueError, TypeError, EOFError, RuntimeError, KeyError, UnpicklingError):
                        st.error(f"{label} could not run. Check that its Colab export and package versions match.")
            if len(results) > 1:
                st.session_state["lemma_results"] = results
                st.session_state["lemma_result_input"] = entered, selected

    if st.session_state.get("lemma_result_input") == (entered, selected) and "lemma_results" in st.session_state:
        st.subheader("Predicted lemmas")
        st.dataframe(pd.DataFrame(st.session_state["lemma_results"]), hide_index=True, width="stretch")

    st.divider()
    render_validation()


def render_learner():
    st.markdown(
        """
        <div class="rolingo-hero learner">
            <h1>Learner</h1>
            <p>Start with an unfamiliar word, a phrase or a whole Rojak message.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    text_input("learner", "What would you like to understand?", "Type a word or paste a message…")
    st.info("Vocabulary explanations and the quiz will appear here once they’re connected.")


st.set_page_config(page_title="Rolingo", page_icon="🌱", layout="wide")
st.markdown(PAGE_STYLE, unsafe_allow_html=True)
st.markdown(
    '<div class="rolingo-brand"><span class="rolingo-mark" aria-hidden="true">R</span> Rolingo</div>',
    unsafe_allow_html=True,
)

page = st.radio("Choose a page", ("Lemmatize", "Learner"), horizontal=True, label_visibility="collapsed")
if page == "Lemmatize":
    render_lemmatize()
else:
    render_learner()
