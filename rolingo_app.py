"""Rolingo Streamlit interface.

Run with: streamlit run rolingo_app.py
Place the model and validation exports from Colab Stage 6.6 next to this file.
Place the evaluated Colab rolingo_assets.json beside this file for vocabulary and next-word suggestions.
"""

import json
import random
import re
from collections import Counter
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
INDEPENDENT_METRICS_FILE = "stage7_independent_test_extended_metrics.csv"
CONDITIONS = {
    "Without Dictionary Preprocessing": "Without dictionary",
    "With Dictionary Preprocessing": "With dictionary",
}
# Same token pattern as tokenize_raw in the notebook.
TOKEN_PATTERN = re.compile(r"\d+(?:[.,]\d+)+|[^\W_]+(?:[-'’][^\W_]+)*", re.UNICODE)
EXAMPLE = "Jange lupe bawok payung kalau hujo."
MAX_INPUT_CHARS = 2000
RECOMMENDER_EXAMPLE = "aku nak"
PAGE_STYLE = """
<style>
.stApp { background: #f7faf8; color: #182d25; }
[data-testid="stHeader"] { background: #f7faf8; }
[data-testid="stAppViewContainer"] .block-container { max-width: 1080px; padding: 2.4rem 1.4rem 4rem; }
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
.st-key-main_navigation [data-testid="stRadio"] [role="radiogroup"] { gap: .8rem; flex-wrap: nowrap; }
.st-key-main_navigation [data-testid="stRadio"] label {
    display: flex; align-items: center; min-height: 4.2rem; width: 100%;
    box-sizing: border-box; border: 2px solid #d2e3d8; border-radius: 1rem;
    padding: .9rem 1.1rem; background: #fff; box-shadow: 0 2px 8px #1b54300d;
    font-size: 1.08rem; font-weight: 750; transition: border-color .15s, background .15s, transform .15s;
}
.st-key-main_navigation [data-testid="stRadio"] label:has(input:checked) {
    border-color: #31826a; background: #e3f4e9; box-shadow: 0 3px 12px #1b54301a;
}
.st-key-main_navigation [data-testid="stRadio"] label:hover { border-color: #78a98f; transform: translateY(-1px); }
.st-key-main_navigation [data-testid="stRadio"] label p { font-size: 1.08rem; font-weight: 750; }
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
    separator = " " if text and not text[-1].isspace() else ""
    return text + separator + word + " "


def append_suggestion(word: str):
    current = st.session_state.get("lemma_input", "")
    updated = text_with_suggestion(current, word)
    if len(updated) <= MAX_INPUT_CHARS:
        set_example("lemma", updated)


def recommend_words(text, recommendations):
    """Use the same two-word backoff and ranking evaluated in Colab Stage 8.2."""
    segment = CONTEXT_BOUNDARY.split(text.casefold())[-1]
    words = TOKEN_PATTERN.findall(segment)
    for size in range(min(2, len(words)), -1, -1):
        context = " ".join(words[-size:]) if size else ""
        candidates = recommendations.get(context)
        if isinstance(candidates, list) and candidates:
            return [word for word in candidates if isinstance(word, str)][:3]
    return []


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
    st.caption("Press Ctrl+Enter or click outside the text box to refresh. Click a word to add it.")


def show_vocabulary(entries, assets):
    entered = text_input("learner", "What would you like to understand?", "Type a word or paste a message…")
    if st.button("Look up words", icon=":material/search:", key="look_up", type="primary"):
        st.session_state["lookup_input"] = entered

    if st.session_state.get("lookup_input") != entered:
        return
    if not entered.strip():
        st.warning("Enter a word, phrase or message to look up.")
        return

    glossary = learner_glossary()
    matches, unmatched = matching_entries(entered, entries, reviewed_spellings(assets), glossary)
    if not matches:
        st.info("No matching explanation was found.")
    else:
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

    if unmatched:
        st.markdown("**No explanation found**")
        st.text(", ".join(unmatched))

        if glossary or entries:
            render_learner_suggestions(unmatched, entries, glossary)


def render_learner_suggestions(unmatched, entries, glossary):
    if not st.checkbox("Check possible model matches", key="learner_model_matches"):
        return

    words = [word.casefold() for word in unmatched[:20]]
    votes = [Counter() for word in words]
    available = 0
    with st.spinner("Checking possible lemmas…"):
        for label, (filename, _) in MODEL_EXPORTS.items():
            path = locate_export(filename)
            if path is None:
                continue
            try:
                predictions = predict_model(label, words, path)
            except (ImportError, OSError, ValueError, TypeError, EOFError, RuntimeError, KeyError, UnpicklingError):
                continue

            available += 1
            for counts, word, prediction in zip(votes, words, predictions, strict=True):
                lemma = prediction.strip().casefold()
                if lemma != word:
                    counts[lemma] += 1

    if available < 2:
        st.info("Possible matches need at least two working model exports.")
        return

    candidates = []
    for label, counts in zip(unmatched, votes):
        for lemma, agreeing in counts.items():
            if agreeing < 2:
                continue
            definition = glossary.get(lemma)
            if definition is None and lemma in entries:
                definition = (entries[lemma]["meaning"], entries[lemma].get("example", ""))
            if definition is not None:
                candidates.append({
                    "Input": label, "Possible lemma": lemma, "Meaning of possible lemma": definition[0],
                    "Models agreeing": f"{agreeing}/{available}",
                })

    if candidates:
        st.caption("Possible matches are model guesses backed by an existing definition. Check the sentence before using them.")
        st.dataframe(pd.DataFrame(candidates), hide_index=True, width="stretch")
    else:
        st.info("No supported match was suggested by at least two models.")
    if len(unmatched) > len(words):
        st.caption("Checked the first 20 unmatched words.")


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
    if len({entry["standard"] for entry in entries.values() if entry["standard"] != entry["word"]}) < 2:
        st.info("Add at least two reviewed vocabulary entries with different standard forms to start a quiz.")
        return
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
        "Exact matches with and without dictionary preprocessing in Colab"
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


def render_independent_test_metrics():
    """Show the extended metrics exported by the notebook's independent test stage."""
    st.subheader("Independent test results")
    st.caption("Stage 7 · Extended model metrics on the independent test set")
    path = locate_export(INDEPENDENT_METRICS_FILE)
    if path is None:
        st.info(
            f"The results panel reads `{INDEPENDENT_METRICS_FILE}`. "
            "Save the Stage 7 CSV and upload it beside app.py in your GitHub repository."
        )
        return

    try:
        data = pd.read_csv(path)
        if data.empty:
            raise ValueError("The metrics file is empty")
        model_column = next((c for c in data.columns if c.strip().casefold() in {"model", "model name", "classifier"}), None)
        if model_column is None:
            raise ValueError("Missing model column")

        # Accept common Stage 7 header variations while preserving the CSV's original names.
        aliases = {
            "accuracy": ("accuracy", "accuracy (%)", "test accuracy", "test accuracy (%)", "lemmatisation accuracy (%)"),
            "precision": ("precision", "precision (%)", "weighted precision", "weighted precision (%)", "precision score", "precision score (%)"),
            "recall": ("recall", "recall (%)", "weighted recall", "weighted recall (%)", "recall score", "recall score (%)"),
            "f1 score": ("f1", "f1 score", "f1-score", "f1 (%)", "f1 score (%)", "weighted f1", "weighted f1 score", "weighted f1 score (%)"),
        }
        metric_columns = {}
        used = set()
        for metric, variants in aliases.items():
            normalised_variants = {re.sub(r"[^a-z0-9]+", "", value.casefold()) for value in variants}
            column = next((
                c for c in data.columns
                if re.sub(r"[^a-z0-9]+", "", c.casefold()) in normalised_variants and c not in used
            ), None)
            if column is not None:
                metric_columns[metric.title()] = column
                used.add(column)
        if not metric_columns:
            raise ValueError("No accuracy, precision, recall or F1 metric columns found")

        display = data[[model_column, *metric_columns.values()]].copy()
        display.rename(columns={model_column: "Model", **{v: k for k, v in metric_columns.items()}}, inplace=True)
        for metric in metric_columns:
            display[metric] = pd.to_numeric(display[metric], errors="coerce")
            if display[metric].notna().any() and display[metric].max() <= 1:
                display[metric] *= 100
        if display[list(metric_columns)].isna().all(axis=None):
            raise ValueError("Metrics are not numeric")

        chart_data = display.melt(id_vars="Model", var_name="Metric", value_name="Score").dropna(subset=["Score"])
        chart = alt.Chart(chart_data).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=220)),
            xOffset=alt.XOffset("Metric:N"),
            y=alt.Y("Score:Q", title="Score (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Metric:N", title="Metric", scale=alt.Scale(range=["#326c95", "#31826a", "#d18a55", "#8057a5"])),
            tooltip=["Model:N", "Metric:N", alt.Tooltip("Score:Q", format=".2f")],
        ).properties(height=300)
        st.altair_chart(chart, width="stretch")
        st.dataframe(display, hide_index=True, width="stretch")
        st.download_button(
            "Download independent test metrics",
            data=path.read_bytes(),
            file_name=INDEPENDENT_METRICS_FILE,
            mime="text/csv",
            icon=":material/download:",
        )
    except (OSError, ValueError, TypeError, pd.errors.ParserError):
        st.error(
            f"`{INDEPENDENT_METRICS_FILE}` could not be read. Check that it is the Stage 7 extended metrics CSV "
            "with a Model column and numeric accuracy, precision, recall or F1 columns."
        )


def render_results():
    st.markdown(
        '<div class="rolingo-hero"><h1>Results</h1>'
        '<p>Review the independent test metrics and validation accuracy comparisons.</p></div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        render_independent_test_metrics()
    st.write("")
    with st.container(border=True):
        render_validation()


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


def render_predictions(text, results, assets, normalisation=None):
    matches = list(TOKEN_PATTERN.finditer(text))
    tokens = results["Original word"]
    forms, lemmas = reviewed_tokens(matches, assets)
    if normalisation is not None:
        forms = [row["normalised_word"] or token for token, row in zip(tokens, normalisation, strict=True)]
        wording_label = "After Colab full preprocessing"
    else:
        wording_label = "Reviewed wording"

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

    st.subheader("Word-by-word comparison")
    columns = {"Original word": tokens}
    if "Normalised input" in results:
        columns["Normalised input"] = results["Normalised input"]
    columns.update({label: results[label] for label in model_labels})
    header = "".join(f'<th scope="col">{escape(label)}</th>' for label in columns)
    rows = []
    for index, row in enumerate(zip(*columns.values(), strict=True)):
        cells = [f'<th scope="row">{escape(row[0])}</th>']
        for label, value in zip(list(columns)[1:], row[1:], strict=True):
            if label in model_statuses:
                status = model_statuses[label][index]
            else:
                status = "unchanged"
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

    if model_labels:
        with st.expander("Full-sentence predictions"):
            for model in model_labels:
                st.markdown(
                    f'<section class="rolingo-sentence model"><div class="rolingo-kicker">'
                    f'{escape(model)}</div>'
                    f'<p dir="auto">{sentence_markup(text, matches, results[model], model_statuses[model])}</p>'
                    f'</section>',
                    unsafe_allow_html=True,
                )
            if any("unverified" in statuses for statuses in model_statuses.values()):
                st.caption("Amber marks a model change without a matching reviewed entry.")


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
    resource = locate_export(PREPROCESSING_FILE)
    if resource is None:
        st.caption("Using the reviewed dictionary. Add the Colab export to enable full preprocessing.")
    else:
        st.caption("Colab full preprocessing runs automatically for every selected model.")

    if st.button("Lemmatize text", type="primary", icon=":material/auto_fix_high:"):
        st.session_state.pop("lemma_results", None)
        matches = list(TOKEN_PATTERN.finditer(entered))
        tokens = [match.group() for match in matches]
        if not tokens:
            st.warning("Enter at least one word to lemmatize.")
        elif not selected:
            st.warning("Choose at least one model.")
        else:
            normalisation = None
            with st.spinner("Finding base forms…"):
                if resource is not None:
                    try:
                        normalise = get_full_normaliser(str(resource), resource.stat().st_mtime_ns)
                        normalisation = [normalise(token) for token in tokens]
                    except (ImportError, OSError, ValueError, TypeError, KeyError):
                        st.error("Full preprocessing could not run. Check that the preprocessing module, Colab export and RapidFuzz are installed.")
                if resource is None or normalisation is not None:
                    if normalisation is not None:
                        forms = [row["normalised_word"] or token for token, row in zip(tokens, normalisation, strict=True)]
                    else:
                        forms = reviewed_tokens(matches, assets)[0]
                    words = [form.casefold() for form in forms]
                    results = {"Original word": tokens, "Normalised input": words}

                    for label in selected:
                        filename = MODEL_EXPORTS[label][0]
                        path = locate_export(filename)
                        if path is None:
                            continue
                        try:
                            results[label] = predict_model(label, words, path)
                        except ImportError:
                            st.error(f"{label} needs its Python dependencies. Check the project's requirements.txt.")
                        except (OSError, ValueError, TypeError, EOFError, RuntimeError, KeyError, UnpicklingError):
                            st.error(f"{label} could not run. Check that its Colab export and package versions match.")

                    st.session_state["lemma_results"] = results
                    st.session_state["lemma_normalisation"] = normalisation
                    st.session_state["lemma_result_input"] = entered, selected, resource

    if st.session_state.get("lemma_result_input") == (entered, selected, resource) and "lemma_results" in st.session_state:
        render_predictions(entered, st.session_state["lemma_results"], assets, st.session_state["lemma_normalisation"])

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
    st.caption("Definitions come from the reviewed Colab vocabulary and glossary.")
    if mode == "Word lookup":
        show_vocabulary(entries, assets)
    else:
        render_quiz(entries)


st.set_page_config(page_title="Rolingo", page_icon="🌱", layout="wide")
st.markdown(PAGE_STYLE, unsafe_allow_html=True)
st.markdown(
    '<div class="rolingo-brand"><span class="rolingo-mark" aria-hidden="true">R</span> Rolingo</div>',
    unsafe_allow_html=True,
)

with st.container(key="main_navigation"):
    st.markdown("#### Choose a section")
    page = st.radio(
        "Choose a section", ("Lemmatize", "Learner", "Results"),
        label_visibility="collapsed", key="main_page",
        format_func=lambda value: {
            "Lemmatize": "✎  Lemmatize · Convert Rojak words to base forms",
            "Learner": "📚  Learner · Look up words and practise",
            "Results": "📊  Results · View accuracy, precision, recall and F1",
        }[value],
    )
assets = project_assets()
if page == "Lemmatize":
    render_lemmatize(assets)
elif page == "Learner":
    render_learner(assets)
else:
    render_results()
