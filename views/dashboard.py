"""views/dashboard.py - Main dashboard shown right after login."""
import streamlit as st

import config
from database import database as db
from utils import charts
from utils.ui import empty_state, esc, metric_card, render, sentiment_badge


def _go_to_analyzer():
    """Button callback: switch the sidebar navigation to the analyzer page."""
    st.session_state["current_page"] = config.PAGE_ANALYZER


def render_page(user):
    df = db.get_predictions_df(user["id"])
    total = len(df)
    positive = int((df["sentiment"] == config.POSITIVE).sum())
    negative = int((df["sentiment"] == config.NEGATIVE).sum())
    positive_rate = f"{positive / total * 100:.0f}%" if total else "—"

    first_name = (user["full_name"].split() or [user["username"]])[0]

    render(
        f"""
        <div class="ts-hero">
            <h2>Welcome back, <span class="ts-grad-text">{esc(first_name)}</span> 👋</h2>
            <p><b>{config.APP_NAME}</b> reads a tweet and tells you whether its tone is
            <b>Positive</b> or <b>Negative</b>. It uses Natural Language Processing (text cleaning,
            stopword removal, Porter stemming and TF-IDF) with a Logistic Regression model
            trained on the Sentiment140 dataset of 1.6&nbsp;million tweets.</p>
        </div>
        """
    )

    # ---- Metric cards ----
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Total predictions", total, "🧠", "blue"), unsafe_allow_html=True)
    c2.markdown(metric_card("Positive", positive, "😊", "green"), unsafe_allow_html=True)
    c3.markdown(metric_card("Negative", negative, "😞", "red"), unsafe_allow_html=True)
    c4.markdown(metric_card("Positive rate", positive_rate, "📈", "purple", "of your predictions"),
                unsafe_allow_html=True)

    st.write("")

    if total == 0:
        empty_state("🚀", "No predictions yet",
                    "Analyze your first tweet to see your distribution and history here.")
        st.button("Analyze your first tweet  →", type="primary", on_click=_go_to_analyzer, key="cta_empty")
        return

    # ---- Distribution + recent predictions ----
    left, right = st.columns([1, 1.25])
    with left:
        st.markdown("#### Prediction distribution")
        st.plotly_chart(charts.donut_chart(df), key="dash_donut")
    with right:
        st.markdown("#### Recent predictions")
        for row in df.head(5).itertuples():
            tweet = row.tweet if len(row.tweet) <= 140 else row.tweet[:137] + "..."
            render(
                f"""
                <div class="ts-row">
                    <div>{sentiment_badge(row.sentiment)}</div>
                    <div class="ts-row-main">
                        <div class="ts-row-text">{esc(tweet)}</div>
                        <div class="ts-row-meta">{esc(row.created_display)}</div>
                    </div>
                </div>
                """
            )

    st.button("🔍  Analyze a new tweet", type="primary", on_click=_go_to_analyzer, key="cta_main")
