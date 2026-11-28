"""views/about.py - Explains the project, the NLP pipeline and the model."""
import streamlit as st

import config
from utils.ui import page_header, render


def _card(title, body):
    return f'<div class="ts-card"><h3>{title}</h3><p>{body}</p></div>'


def render_page(vectorizer=None):
    page_header("About <span class='ts-grad-text'>TweetSense</span>",
                "How a raw tweet becomes a Positive or Negative prediction.")

    render(
        '<div class="ts-grid">'
        + _card("🐦 Twitter Sentiment Analysis",
                "Sentiment analysis automatically decides whether a piece of text expresses a positive "
                "or negative opinion. Applied to tweets, it helps measure public opinion about movies, "
                "brands, products or events at a scale no human could read.")
        + _card("🧠 What is NLP?",
                "Natural Language Processing (NLP) is the branch of AI that lets computers work with "
                "human language. Because models understand numbers rather than words, NLP turns text "
                "into clean, numeric features a classifier can learn from.")
        + _card("📚 Sentiment140 dataset",
                "A public dataset of about 1.6 million tweets labelled Positive or Negative. Labels were "
                "assigned automatically from emoticons such as :) and :( - so they are useful but "
                "slightly noisy.")
        + "</div>"
    )

    st.markdown("### 🔄 Project workflow")
    steps = ["Raw Tweet", "Text Cleaning", "Stopword Removal", "Stemming", "TF-IDF", "Logistic Regression", "Sentiment Prediction"]
    flow = '<span class="ts-arrow">→</span>'.join(f'<span class="ts-step">{s}</span>' for s in steps)
    render(f'<div class="ts-card"><div class="ts-flow">{flow}</div></div>')
    st.write("")

    st.markdown("### 🛠️ Pipeline steps")
    render(
        '<div class="ts-grid">'
        + _card("1 · Text preprocessing",
                "Keep only letters, convert to lowercase and split the tweet into words. URLs, numbers, "
                "punctuation and emojis become spaces. This is exactly what was done during training.")
        + _card("2 · Stopword removal",
                "Very common words such as <i>the, is, and, to</i> carry little sentiment, so NLTK's English "
                "stopword list is used to drop them.")
        + _card("3 · Porter stemming",
                "Words are reduced to a root form: <i>loving, loved, loves → love</i>. This groups related "
                "words together and shrinks the vocabulary.")
        + _card("4 · TF-IDF vectorization",
                "Term Frequency-Inverse Document Frequency gives each word a weight: high when a word is "
                "frequent in this tweet but rare overall, so distinctive words matter most.")
        + _card("5 · Logistic Regression",
                "A fast, interpretable linear classifier. It combines the TF-IDF weights into a probability "
                "between 0 and 1; above 0.5 means Positive, otherwise Negative.")
        + "</div>"
    )

    st.markdown("### 🎯 Model performance")
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="ts-card ts-metric ts-accent-green"><div class="ts-metric-label">Training accuracy</div>'
                f'<div class="ts-metric-value">{config.TRAIN_ACCURACY}%</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="ts-card ts-metric ts-accent-purple"><div class="ts-metric-label">Testing accuracy</div>'
                f'<div class="ts-metric-value">≈ {config.TEST_ACCURACY}%</div></div>', unsafe_allow_html=True)
    vocab = f"{len(vectorizer.vocabulary_):,}" if vectorizer is not None and hasattr(vectorizer, "vocabulary_") else "—"
    c3.markdown(f'<div class="ts-card ts-metric"><div class="ts-metric-label">TF-IDF vocabulary</div>'
                f'<div class="ts-metric-value">{vocab}</div><div class="ts-metric-sub">words known to the model</div></div>',
                unsafe_allow_html=True)

    render(
        '<p class="ts-note">These accuracy figures were recorded during model training and testing in my '
        "notebook on a held-out Sentiment140 split. They are <b>not</b> live evaluation results and do not "
        "measure the predictions you make in this app.</p>"
    )

    st.markdown("### ⚠️ Known limitations")
    render(
        '<div class="ts-card"><p>• The model is <b>binary</b>: every tweet is Positive or Negative, there is no Neutral class.<br>'
        "• It reads word frequency, so <b>sarcasm</b>, negation (<i>\"not good\"</i>) and slang can fool it.<br>"
        "• It was trained on English tweets from 2009, so newer slang and emojis are unknown to it.<br>"
        "• Sentiment140 labels come from emoticons, not human reading, so some training labels are noisy.</p></div>"
    )
