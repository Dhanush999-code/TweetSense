"""views/analytics.py - Charts built from the user's REAL stored predictions."""
import pandas as pd
import streamlit as st

import config
from database import database as db
from utils import charts
from utils.ui import empty_state, metric_card, page_header


def render_page(user):
    page_header("Analytics & <span class='ts-grad-text'>Insights</span>",
                "Interactive charts based on your own prediction history.")

    df = db.get_predictions_df(user["id"])
    if df.empty:
        empty_state("📊", "No data to analyse yet",
                    "Make a few predictions first - these charts are built from your real history.")
        return

    total = len(df)
    positive = int((df["sentiment"] == config.POSITIVE).sum())
    avg_conf = df["confidence"].mean()
    busiest = df.groupby(df["created_local"].dt.date).size().idxmax()

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Predictions", total, "🧠", "blue"), unsafe_allow_html=True)
    c2.markdown(metric_card("Positive share", f"{positive / total * 100:.0f}%", "😊", "green"),
                unsafe_allow_html=True)
    c3.markdown(metric_card("Avg. model confidence",
                            f"{avg_conf * 100:.0f}%" if pd.notna(avg_conf) else "—", "🎯", "purple",
                            "not the same as accuracy"), unsafe_allow_html=True)
    c4.markdown(metric_card("Busiest day", busiest.strftime("%d %b"), "📅", "blue"), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Positive vs Negative")
        st.plotly_chart(charts.donut_chart(df), key="an_donut")
    with right:
        st.markdown("#### Sentiment counts")
        st.plotly_chart(charts.bar_chart(df), key="an_bar")

    st.markdown("#### Total predictions over time")
    st.plotly_chart(charts.predictions_over_time(df), key="an_time")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Daily sentiment trend")
        st.plotly_chart(charts.daily_sentiment_trend(df), key="an_daily")
    with right:
        st.markdown("#### Recent predictions: P(Positive)")
        figure = charts.recent_probability_trend(df)
        if figure is None:
            st.info("No stored probabilities available for this chart.")
        else:
            st.plotly_chart(figure, key="an_recent")
