# Rolingo
# Rolingo

Rolingo is a Streamlit app for exploring Malaysian Rojak, an informal style of writing that mixes Malay and English. Its main feature is lemmatisation, which identifies the base forms of words in a message.

## Features

- **Lemmatize** — Enter a word, phrase or sentence to see each original word alongside its predicted lemma.
- **Learner** — Enter an unfamiliar word, phrase or message. Vocabulary explanations and quizzes are planned for a future version.

## Run locally

1. Download `stage6_model1_char_ngram_logistic.joblib` from Stage 6.6.2 of the Rolingo Colab notebook and place it next to `rolingo_app.py`.
2. Open a terminal in the project folder and run:

   ```bash
   python -m pip install -r requirements.txt
   python -m streamlit run rolingo_app.py
   ```

## Lemmatisation model

The app uses a character n-gram and Logistic Regression model trained in Google Colab. It predicts a word-level edit, such as removing a prefix, and applies that edit to produce the lemma.

## Dataset

The model was developed using the `text` field of the [Manglish NLP Dataset](https://huggingface.co/datasets/vexccz/manglish-nlp-dataset).
