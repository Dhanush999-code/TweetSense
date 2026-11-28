"""views/analyzer.py - The main ML feature: analyse one tweet."""
import streamlit as st

import config
from database import database as db
from utils import prediction
from utils.ui import esc, page_header, probability_bar, render

INPUT_KEY = "tweet_input"
RESULT_KEY = "last_result"


# ---- Button callbacks (run BEFORE the script reruns, so they may edit widget state) ----
def _use_example(text):
    st.session_state[INPUT_KEY] = text
    st.session_state.pop(RESULT_KEY, None)


def _clear_input():
    st.session_state[INPUT_KEY] = ""
    st.session_state.pop(RESULT_KEY, None)


def _result_card(result):
    """Build the big coloured result card."""
    is_pos = result["label"] == config.POSITIVE
    css = "pos" if is_pos else "neg"
    emoji = "😊" if is_pos else "😞"

    if result["confidence"] is not None:
        confidence_text = f"Model confidence: {result['confidence'] * 100:.1f}%"
        bars = (
            probability_bar("Positive", result["prob_positive"], "ts-fill-pos")
            + probability_bar("Negative", result["prob_negative"], "ts-fill-neg")
        )
    else:
        confidence_text = "Probability not available for this model"
        bars = ""

    return f"""
    <div class="ts-result ts-result-{css}">
        <div class="ts-result-head">
            <div class="ts-result-emoji">{emoji}</div>
            <div>
                <div class="ts-result-label">{esc(result['label'])} sentiment</div>
                <div class="ts-result-sub">{confidence_text}</div>
            </div>
        </div>
        {bars}
        <div class="ts-quote">“{esc(result['tweet'])}”</div>
        <div class="ts-note">
            ℹ️ Confidence is the probability the model assigns to its own answer.
            It is <b>not</b> a guarantee that the prediction is correct — the model
            is about 78% accurate on its test data and can be wrong, especially with sarcasm.
        </div>
    </div>
    """


def render_page(model, vectorizer, user):
    page_header("Sentiment <span class='ts-grad-text'>Analyzer</span>",
                "Paste any tweet or short text and let the model judge its tone.")

    st.session_state.setdefault(INPUT_KEY, "")

    # ---- Input ----
    st.text_area(
        "Tweet text",
        key=INPUT_KEY,
        height=170,
        max_chars=config.MAX_TWEET_LENGTH,
        placeholder="e.g. I absolutely love this new movie! It is amazing.",
        label_visibility="collapsed",
    )
    text = st.session_state[INPUT_KEY]
    words = len(text.split())
    st.caption(f"📝 {len(text)} / {config.MAX_TWEET_LENGTH} characters · {words} word{'s' if words != 1 else ''}")

    col_analyze, col_clear = st.columns([3, 1])
    analyze = col_analyze.button("🔍  Analyze Sentiment", type="primary", key="analyze_btn")
    col_clear.button("🧹  Clear", on_click=_clear_input, key="clear_btn")

    # ---- Examples ----
    st.markdown("**Try an example**")
    example_cols = st.columns(len(config.EXAMPLE_TWEETS))
    for i, (label, example) in enumerate(config.EXAMPLE_TWEETS):
        example_cols[i].button(label, key=f"example_{i}", on_click=_use_example, args=(example,))

    # ---- Run prediction ----
    if analyze:
        try:
            with st.spinner("Analyzing..."):
                result = prediction.predict_sentiment(text, model, vectorizer)
                db.add_prediction(user["id"], result["tweet"], result)
            st.session_state[RESULT_KEY] = result
            st.toast("Saved to your history", icon="✅")
        except prediction.InvalidInputError as error:
            st.session_state.pop(RESULT_KEY, None)
            st.warning(str(error))
        except Exception as error:   # unexpected problem: show a safe message
            st.session_state.pop(RESULT_KEY, None)
            st.error(f"Something went wrong while analysing the text: {error}")

    # ---- Show the latest result (kept in session state across reruns) ----
    result = st.session_state.get(RESULT_KEY)
    if result:
        st.write("")
        render(_result_card(result))
        with st.expander("🔬 See how the model read your text"):
            st.markdown("After cleaning, stopword removal and stemming, the model received:")
            st.code(result["cleaned_text"], language=None)
