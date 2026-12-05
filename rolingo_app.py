"""Rolingo Streamlit interface.

Run with: streamlit run rolingo_app.py
Place the model and validation exports from Colab Stage 6.6 next to this file.
Use export_rolingo_assets.py for the project vocabulary and recommendation data.
"""

import json
import random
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
[data-testid="stExpander"] summary { border-radius: .7rem; }
.rolingo-celebrate {
    font-size: 3rem; color: #205f48; width: max-content;
    animation: rolingo-pop .45s ease-out both;
}
@keyframes rolingo-pop { from { opacity: 0; transform: scale(.6) rotate(-12deg); } to { opacity: 1; transform: scale(1) rotate(0); } }
@keyframes rolingo-appear { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: translateY(0); } }
@media (prefers-reduced-motion: reduce) {
    .rolingo-hero, .rolingo-celebrate { animation: none; }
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


ASSET_FILE = "rolingo_assets.json"
CONTEXT_BOUNDARY = re.compile(r"[.!?;\n]+")
STARTER_ENTRIES = {
    "ambo": ("saya", "saya", "I or me in Kelantan Malay.", "Ambo nak balik petang ni."),
    "bawok": ("bawa", "bawa", "To bring or carry.", "Jange lupe bawok payung."),
    "blh": ("boleh", "boleh", "Can or be able to.", "Kita blh mula lepas makan."),
    "dgn": ("dengan", "dengan", "With or together with.", "Aku pergi dgn kawan."),
    "hujo": ("hujan", "hujan", "Rain.", "Hari ni hujo lebat."),
    "jange": ("jangan", "jangan", "Don't, when telling someone to avoid doing something.", "Jange lupa kunci pintu."),
    "jgn": ("jangan", "jangan", "Don't, when telling someone to avoid doing something.", "Jgn risau, semua okay."),
    "kecik": ("kecil", "kecil", "Small.", "Beg kecik tu ringan."),
    "lg": ("lagi", "lagi", "Again, still or more, depending on the sentence.", "Boleh repeat lg?"),
    "lupe": ("lupa", "lupa", "To forget.", "Aku lupe letak mana kunci tu."),
    "mcm": ("macam", "macam", "Like or similar to.", "Bunyi dia mcm lagu lama."),
    "mmg": ("memang", "memang", "Really or indeed, used for emphasis.", "Tempat ni mmg best."),
    "pi": ("pergi", "pergi", "To go.", "Mai kita pi makan dulu."),
    "sbb": ("sebab", "sebab", "Because or reason.", "Aku lambat sbb hujo."),
    "suko": ("suka", "suka", "To like or enjoy.", "Ambo suko dengar lagu ni."),
}
STARTER_RECOMMENDATIONS = {
    "": ["aku", "jom", "boleh"],
    "aku": ["nak", "suko", "lupe"],
    "aku nak": ["makan", "try", "balik"],
    "ambo": ["nak", "suko"],
    "ambo nak": ["balik", "makan"],
    "jom": ["makan", "pi", "try"],
    "jom pi": ["makan", "kedai"],
    "nak": ["makan", "try", "balik"],
    "bawok": ["payung"],
    "lupe bawok": ["payung"],
    "kalau": ["hujo", "boleh"],
}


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
    entries = {
        word: dict(word=word, standard=standard, lemma=lemma, meaning=meaning, example=example)
        for word, (standard, lemma, meaning, example) in STARTER_ENTRIES.items()
    }
    for row in assets.get("learner", []):
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip()
            for key in ("word", "standard", "lemma", "meaning")
        ):
            continue
        word = row["word"].casefold().strip()
        entries[word] = {**row, "word": word, "example": entries.get(word, {}).get("example", "")}
    return entries


def matching_entries(text, entries):
    words = TOKEN_PATTERN.findall(text.casefold())
    max_phrase = max(len(TOKEN_PATTERN.findall(key)) for key in entries)
    matches = {}
    position = 0
    while position < len(words):
        for size in range(min(max_phrase, len(words) - position), 0, -1):
            key = " ".join(words[position:position + size])
            if key in entries:
                matches[key] = entries[key]
                position += size
                break
        else:
            position += 1
    return list(matches.values())


def append_suggestion(word):
    current = st.session_state.get("lemma_input", "")
    separator = " " if current and not current[-1].isspace() else ""
    updated = current + separator + word + " "
    if len(updated) <= 2000:
        st.session_state["lemma_input"] = updated
        st.session_state["lemma_draft"] = updated


def recommend_words(text, recommendations):
    segment = CONTEXT_BOUNDARY.split(text.casefold())[-1]
    words = TOKEN_PATTERN.findall(segment)
    for size in range(min(2, len(words)), -1, -1):
        context = " ".join(words[-size:]) if size else ""
        candidates = recommendations.get(context)
        if isinstance(candidates, list) and candidates:
            return [word for word in candidates if isinstance(word, str)][:3]
    return []


def render_recommendations(text, assets):
    table = assets.get("recommendations") or STARTER_RECOMMENDATIONS
    suggestions = recommend_words(text, table)
    if not suggestions:
        return

    st.markdown("**Next-word suggestions**")
    columns = st.columns(len(suggestions))
    for index, (column, word) in enumerate(zip(columns, suggestions, strict=True)):
        column.button(word, key=f"suggestion_{index}", on_click=append_suggestion, args=(word,),
                      width="stretch", disabled=len(text) + len(word) + 2 > 2000)
    source = "Colab training split" if table is not STARTER_RECOMMENDATIONS else "Starter demo"
    st.caption(f"{source} · Press Ctrl+Enter or click away from the text box to refresh suggestions.")


def show_vocabulary(entries):
    entered = text_input("learner", "What would you like to understand?", "Type a word or paste a message…")
    if st.button("Look up words", key="look_up", type="primary"):
        st.session_state["lookup_input"] = entered

    if st.session_state.get("lookup_input") != entered:
        return
    if not entered.strip():
        st.warning("Enter a word, phrase or message to look up.")
        return

    matches = matching_entries(entered, entries)
    if not matches:
        st.info("No matching entry in the vocabulary. Try bawok, hujo or mcm.")
        return

    st.subheader("Words in your message")
    for row in matches:
        with st.container(border=True):
            st.subheader(row["word"])
            st.text(f"Standard Malay: {row['standard']}   ·   Lemma: {row['lemma']}")
            st.text(row["meaning"])
            if row["example"]:
                st.caption(f"Example: {row['example']}")


def start_quiz(entries):
    choices_by_standard = {}
    for entry in entries.values():
        if entry["standard"] != entry["word"]:
            choices_by_standard.setdefault(entry["standard"], entry)
    questions = []
    standards = list(choices_by_standard)
    for standard in random.sample(standards, min(5, len(standards))):
        options = random.sample([value for value in standards if value != standard], min(3, len(standards) - 1))
        options.append(standard)
        random.shuffle(options)
        questions.append((choices_by_standard[standard], options))
    st.session_state["rolingo_quiz"] = {
        "questions": questions, "index": 0, "score": 0, "answer": None,
        "round": st.session_state.get("rolingo_quiz", {}).get("round", 0) + 1,
    }


def render_quiz(entries):
    st.subheader("Rojak quiz")
    st.caption("Choose the standard Malay form for each Rojak word.")
    quiz = st.session_state.get("rolingo_quiz")
    if st.button("New quiz" if quiz else "Start quiz", key="start_quiz", on_click=start_quiz, args=(entries,)):
        quiz = st.session_state["rolingo_quiz"]
    if not quiz:
        return

    total = len(quiz["questions"])
    index = quiz["index"]
    answered = index + int(quiz["answer"] is not None)
    st.progress(answered / total, text=f"Answered {answered} of {total} · Score {quiz['score']}/{total}")

    if index == total:
        st.markdown('<div class="rolingo-celebrate" aria-hidden="true">✦</div>', unsafe_allow_html=True)
        st.success(f"Quiz complete! You got {quiz['score']} out of {total} correct.")
        return

    entry, options = quiz["questions"][index]
    st.subheader(f"What is the standard Malay form of “{entry['word']}”?")
    if quiz["answer"] is None:
        selected = st.radio("Answer", options, index=None, key=f"quiz_answer_{quiz['round']}_{index}")
        if st.button("Check answer", type="primary"):
            if selected is None:
                st.warning("Choose an answer first.")
            else:
                quiz["answer"] = selected
                quiz["score"] += int(selected == entry["standard"])
                st.rerun()
        return

    if quiz["answer"] == entry["standard"]:
        st.success(f"Correct! {entry['word']} → {entry['standard']}")
    else:
        st.info(f"You chose {quiz['answer']}. The answer is {entry['standard']}.")
    st.text(entry["meaning"])
    if st.button("See score" if index + 1 == total else "Next question", key="next_question", type="primary"):
        quiz["index"] += 1
        quiz["answer"] = None
        st.rerun()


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

    entered = text_input("lemma", "Rojak text", "Type or paste a word, phrase or sentence…")
    render_recommendations(entered, assets)
    selected = st.multiselect("Models", list(MODEL_EXPORTS), default=list(MODEL_EXPORTS))
    dictionary = assets.get("dictionary", {})
    use_dictionary = st.toggle("Apply reviewed dictionary preprocessing", disabled=not dictionary)
    if not dictionary:
        st.caption("Live predictions use original word forms. Add the Colab assets to enable dictionary preprocessing.")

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
            if use_dictionary:
                words = [dictionary.get(word, word) for word in words]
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
                if use_dictionary:
                    results = {"Original word": tokens, "Normalised input": words, **results}
                st.session_state["lemma_results"] = results
                st.session_state["lemma_result_input"] = entered, selected, use_dictionary

    if st.session_state.get("lemma_result_input") == (entered, selected, use_dictionary) and "lemma_results" in st.session_state:
        st.subheader("Predicted lemmas")
        output = pd.DataFrame(st.session_state["lemma_results"])
        st.dataframe(output, hide_index=True, width="stretch")
        st.download_button("Download predictions", output.to_csv(index=False), "rolingo_predictions.csv", "text/csv")

    st.divider()
    render_validation()


def render_learner(assets):
    st.markdown(
        """
        <div class="rolingo-hero learner">
            <h1>Learner</h1>
            <p>Start with an unfamiliar word, a phrase or a whole Rojak message.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    entries = learner_entries(assets)
    mode = st.radio("Learning activity", ("Word lookup", "Quiz"), horizontal=True, key="learning_mode")
    st.caption("Reviewed Colab vocabulary and starter entries" if assets.get("learner") else "Starter vocabulary")
    if mode == "Word lookup":
        show_vocabulary(entries)
    else:
        render_quiz(entries)


st.set_page_config(page_title="Rolingo", page_icon="🌱", layout="wide")
st.markdown(PAGE_STYLE, unsafe_allow_html=True)
st.markdown(
    '<div class="rolingo-brand"><span class="rolingo-mark" aria-hidden="true">R</span> Rolingo</div>',
    unsafe_allow_html=True,
)

page = st.radio("Choose a page", ("Lemmatize", "Learner"), horizontal=True, label_visibility="collapsed")
assets = project_assets()
if page == "Lemmatize":
    render_lemmatize(assets)
else:
    render_learner(assets)
