"""
utils/prediction.py - Loading the saved artifacts and making predictions.

Flow for one tweet:
    raw text -> clean_text() -> vectorizer.transform() -> model.predict_proba()

The model and vectorizer are loaded ONCE per server process using
st.cache_resource, not on every click.
"""
import pickle

import streamlit as st

import config
from utils.preprocessing import clean_text


class ModelLoadError(Exception):
    """Raised when the .sav files are missing or cannot be read."""


class InvalidInputError(ValueError):
    """Raised when the user's text cannot be analysed (empty, no real words...)."""


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def _find_model_file():
    """Return the model path, accepting the common 'trained_model__2_.sav' name."""
    candidates = [config.MODEL_PATH] + [config.MODEL_DIR / n for n in config.MODEL_FALLBACK_NAMES]
    for path in candidates:
        if path.exists():
            return path
    return None


def _load_pickle(path):
    """Load a .sav file saved with pickle (falls back to joblib)."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as first_error:
        try:
            import joblib
            return joblib.load(path)
        except Exception:
            raise ModelLoadError(f"Could not read '{path.name}': {first_error}") from first_error


@st.cache_resource(show_spinner="Loading machine-learning model...")
def load_artifacts():
    """Load (model, vectorizer) once and cache them for all users and reruns."""
    model_path = _find_model_file()
    if model_path is None:
        raise ModelLoadError(f"Model file not found. Expected: {config.MODEL_PATH}")
    if not config.VECTORIZER_PATH.exists():
        raise ModelLoadError(f"Vectorizer file not found. Expected: {config.VECTORIZER_PATH}")

    model = _load_pickle(model_path)
    vectorizer = _load_pickle(config.VECTORIZER_PATH)

    if not hasattr(model, "predict"):
        raise ModelLoadError("trained_model.sav does not contain a valid classifier.")
    if not hasattr(vectorizer, "transform"):
        raise ModelLoadError("vectorizer.sav does not contain a valid vectorizer.")
    return model, vectorizer


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
def validate_tweet(text):
    """Return the stripped text or raise InvalidInputError with a friendly message."""
    if not isinstance(text, str) or not text.strip():
        raise InvalidInputError("Please enter a tweet or some text to analyse.")
    text = text.strip()
    if len(text) > config.MAX_TWEET_LENGTH:
        raise InvalidInputError(
            f"Text is too long. Please keep it under {config.MAX_TWEET_LENGTH} characters."
        )
    return text


def predict_sentiment(text, model, vectorizer):
    """
    Predict the sentiment of one text.

    Returns a dict:
        tweet           original (stripped) text
        cleaned_text    text after preprocessing (what the vectorizer received)
        label           'Positive' or 'Negative'
        confidence      probability of the predicted class (0-1) or None
        prob_positive   P(Positive) or None
        prob_negative   P(Negative) or None

    NOTE: 'confidence' is the model's estimated probability. It is NOT a
    guarantee that the prediction is correct.
    """
    text = validate_tweet(text)

    cleaned = clean_text(text)
    if not cleaned:
        raise InvalidInputError(
            "No meaningful words found. Your text may contain only numbers, symbols, "
            "emojis or very common words (like 'the' or 'is'). Please write a real sentence."
        )

    features = vectorizer.transform([cleaned])
    if features.nnz == 0:
        raise InvalidInputError(
            "None of the words in this text are known to the model's vocabulary. "
            "Please try a different sentence in English."
        )

    predicted_class = model.predict(features)[0]
    label = config.LABELS[int(predicted_class)]

    prob_positive = prob_negative = confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        by_class = {int(c): float(p) for c, p in zip(model.classes_, probabilities)}
        prob_negative = by_class.get(0)
        prob_positive = by_class.get(1)
        confidence = prob_positive if label == config.POSITIVE else prob_negative

    return {
        "tweet": text,
        "cleaned_text": cleaned,
        "label": label,
        "confidence": confidence,
        "prob_positive": prob_positive,
        "prob_negative": prob_negative,
    }
