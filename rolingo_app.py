"""Rolingo Streamlit interface.

Run with: streamlit run rolingo_app.py
Place the model and validation exports from Colab Stage 6.6 next to this file.
Use export_rolingo_assets.py for the project vocabulary and recommendation data.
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
    display: flex; align-items: center; gap: .85rem; margin: 0 0 .85rem;
    color: #182d25; font-size: clamp(2.2rem, 6vw, 3rem); font-weight: 850; letter-spacing: -.035em;
}
.rolingo-mark {
    display: inline-grid; place-items: center; width: 3.55rem; height: 3.55rem;
    border-radius: 1.05rem; background: #205f48; color: #fff;
    font-size: 2rem; transform: rotate(-7deg);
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
@media (max-width: 620px) { .rolingo-sentence-grid { grid-template-columns: 1fr; } }
@media (prefers-reduced-motion: reduce) { .rolingo-lex { animation: none; } }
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

    st.button("Try an example", icon=":material/lightbulb:", key=f"{page}_example", on_click=set_example, args=(page,))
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
    "knp": ("kenapa", "kenapa", "Why, when asking for a reason.", "Knp awak lambat tadi?"),
    "saye": ("saya", "saya", "I or me.", "Saye dah sampai."),
    "tido": ("tidur", "tidur", "To sleep.", "Dia dah tido."),
    "ni": ("ini", "ini", "This, referring to something nearby or being discussed.", "Buku ni baru."),
    "nk": ("nak", "nak", "To want or intend to do something.", "Aku nk keluar kejap."),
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
    if st.button("Look up words", icon=":material/search:", key="look_up", type="primary"):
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
    has_context = len(TOKEN_PATTERN.findall(entered)) > 1
    for row in matches:
        usage = row.get("example") or (entered if has_context else "")
        usage_label = "Example sentence" if row.get("example") else "From your message"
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
    if st.button("New quiz" if quiz else "Start quiz", key="start_quiz", icon=":material/quiz:", on_click=start_quiz, args=(entries,)):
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
        if st.button("Check answer", type="primary", icon=":material/check:"):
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
    if st.button("See score" if index + 1 == total else "Next question", key="next_question", type="primary", icon=":material/arrow_forward:"):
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


def retain_case(source: str, replacement: str) -> str:
    if source.isupper() and len(source) > 1:
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def reviewed_tokens(text, matches, assets):
    entries = learner_entries(assets)
    dictionary = assets.get("dictionary", {})
    forms = []
    lemmas = []
    for index, match in enumerate(matches):
        token = match.group()
        word = token.casefold()
        entry = entries.get(word, {})
        form = dictionary.get(word) or entry.get("standard") or token
        lemma = entry.get("lemma") or form
        # "Ape" also has an English reading. Review only these Malay phrases.
        if word == "ape":
            form = lemma = token
            if index + 1 < len(matches):
                following = matches[index + 1]
                gap = text[match.end():following.start()]
                if gap.isspace() and following.group().casefold() in {"benda", "maksud"}:
                    form = lemma = "apa"
        forms.append(form)
        lemmas.append(lemma)
    return forms, lemmas


def highlight_prediction(token, prediction, reviewed, lemma):
    prediction_key = prediction.casefold()
    if prediction_key == token.casefold():
        return "unchanged"
    if prediction_key in {reviewed.casefold(), lemma.casefold()}:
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
            title = "Unverified model change" if status == "unverified" else "Reviewed word form"
            rendered = f'<mark class="rolingo-{status}" title="{title}">{rendered}</mark>'
        chunks.append(rendered)
        offset = match.end()
    chunks.append(escape(text[offset:]))
    return "".join(chunks)


def render_predictions(text, results, assets):
    matches = list(TOKEN_PATTERN.finditer(text))
    tokens = results["Original word"]
    forms, lemmas = reviewed_tokens(text, matches, assets)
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
        f'<section class="rolingo-sentence safe"><div class="rolingo-kicker">Reviewed wording</div>'
        f'<p dir="auto">{sentence_markup(text, matches, forms)}</p></section></div>',
        unsafe_allow_html=True,
    )
    st.caption("Reviewed wording applies known spellings, keeps other words and preserves punctuation. It may still contain Rojak.")

    if model_labels:
        if len(model_labels) == 1:
            model = model_labels[0]
        else:
            model = st.selectbox("Full model output", model_labels, key="sentence_preview")
        flagged = model_statuses[model].count("unverified")
        st.markdown(
            f'<section class="rolingo-sentence model"><div class="rolingo-kicker">'
            f'Full model output · {escape(model)}</div>'
            f'<p dir="auto">{sentence_markup(text, matches, results[model], model_statuses[model])}</p>'
            f'</section>',
            unsafe_allow_html=True,
        )
        if flagged:
            st.caption(f"Amber marks {flagged} model change{'s' if flagged != 1 else ''} without a matching reviewed entry. Model output shows lemmas and may read differently from the original sentence.")

    st.subheader("Word-by-word comparison")
    columns = {
        "Original word": tokens,
        "Reviewed lemma": [
            lemma if lemma.casefold() != token.casefold() or
            token.casefold() in assets.get("dictionary", {}) else ""
            for token, lemma in zip(tokens, lemmas, strict=True)
        ],
    }
    columns.update({name: values for name, values in results.items() if name != "Original word"})
    header = "".join(f'<th scope="col">{escape(label)}</th>' for label in columns)
    rows = []
    for index, row in enumerate(zip(*columns.values(), strict=True)):
        cells = [f'<th scope="row">{escape(row[0])}</th>']
        for label, value in zip(list(columns)[1:], row[1:], strict=True):
            if label in model_statuses:
                status = model_statuses[label][index]
            else:
                status = "reviewed" if label == "Reviewed lemma" and value else "unchanged"
            title = ' title="Unverified model change"' if status == "unverified" else ""
            cells.append(f'<td><span class="rolingo-{status}"{title}>{escape(value) if value else "—"}</span></td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    st.markdown(
        f'<div class="rolingo-table" tabindex="0" role="region" aria-label="Word-by-word comparison">'
        f'<table><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>',
        unsafe_allow_html=True,
    )
    st.download_button(
        "Download predictions", pd.DataFrame(columns).to_csv(index=False), "rolingo_predictions.csv",
        "text/csv", icon=":material/download:",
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

    entered = text_input("lemma", "Rojak text", "Type or paste a word, phrase or sentence…")
    render_recommendations(entered, assets)
    selected = st.multiselect("Models", list(MODEL_EXPORTS), default=list(MODEL_EXPORTS))
    dictionary = assets.get("dictionary", {})
    use_dictionary = st.toggle("Apply reviewed dictionary preprocessing", disabled=not dictionary)
    if not dictionary:
        st.caption("Live predictions use original word forms. Add the Colab assets to enable dictionary preprocessing.")

    if st.button("Lemmatize text", type="primary", icon=":material/auto_fix_high:"):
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
            if use_dictionary:
                results = {"Original word": tokens, "Normalised input": words, **results}
            st.session_state["lemma_results"] = results
            st.session_state["lemma_result_input"] = entered, selected, use_dictionary

    if st.session_state.get("lemma_result_input") == (entered, selected, use_dictionary) and "lemma_results" in st.session_state:
        render_predictions(entered, st.session_state["lemma_results"], assets)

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
    mode = st.radio(
        "Learning activity", ("Word lookup", "Quiz"), horizontal=True, key="learning_mode",
        format_func=lambda value: {"Word lookup": "📖  Word lookup", "Quiz": "🧩  Quiz"}[value],
    )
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

page = st.radio(
    "Choose a page", ("Lemmatize", "Learner"), horizontal=True, label_visibility="collapsed",
    format_func=lambda value: {"Lemmatize": "✎  Lemmatize", "Learner": "📚  Learner"}[value],
)
assets = project_assets()
if page == "Lemmatize":
    render_lemmatize(assets)
else:
    render_learner(assets)
