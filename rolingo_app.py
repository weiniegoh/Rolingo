"""Rolingo Streamlit interface.

Run with: streamlit run rolingo_app.py
Lemmatisation uses the Model 1 joblib export from Colab Stage 6.6.2.
"""

import json
import re
from pathlib import Path

import joblib
import streamlit as st


MODEL_NAME = "stage6_model1_char_ngram_logistic.joblib"
MODEL_PATHS = (Path(__file__).resolve().parent / MODEL_NAME, Path("/content") / MODEL_NAME)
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


@st.cache_resource
def load_model(path: str, modified_at: int):
    """Load the project's own Colab model and refresh if the export changes."""
    return joblib.load(path)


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


def render_lemmatize():
    st.markdown(
        """
        <div class="rolingo-hero">
            <h1>Lemmatize</h1>
            <p>Enter a Rojak word or sentence to see the predicted base form of each word.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    entered = text_input("lemma", "Rojak text", "Type or paste a word, phrase or sentence…")
    if st.button("Lemmatize text", type="primary"):
        tokens = TOKEN_PATTERN.findall(entered)
        model_path = next((path for path in MODEL_PATHS if path.is_file()), None)
        if not tokens:
            st.warning("Enter at least one word to lemmatize.")
        elif model_path is None:
            st.info(f"Add the Colab model export `{MODEL_NAME}` next to this app to enable predictions.")
        else:
            try:
                with st.spinner("Finding base forms…"):
                    model = load_model(str(model_path), model_path.stat().st_mtime_ns)
                    words = [token.casefold() for token in tokens]
                    actions = model.predict(words)
                    st.session_state["lemma_results"] = [
                        {"Original word": token, "Predicted lemma": apply_edit_action(word, action)}
                        for token, word, action in zip(tokens, words, actions, strict=True)
                    ]
                    st.session_state["lemma_result_input"] = entered
            except (OSError, ValueError, TypeError, ImportError, EOFError):
                st.error("The model could not be loaded or run. Check the export and use the scikit-learn version from Colab.")
                st.session_state.pop("lemma_results", None)

    if "lemma_results" in st.session_state and st.session_state.get("lemma_result_input") == entered:
        st.subheader("Predicted lemmas")
        st.caption("Character n-gram + Logistic Regression · word-level predictions")
        st.dataframe(st.session_state["lemma_results"], hide_index=True, width="stretch")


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
