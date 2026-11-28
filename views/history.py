"""views/history.py - Browse, search, filter, export and clear past predictions."""
import pandas as pd
import streamlit as st

import config
from database import database as db
from utils.ui import empty_state, esc, page_header, render, sentiment_badge


def render_page(user):
    page_header("Prediction <span class='ts-grad-text'>History</span>",
                "Every tweet you analysed, stored privately in your account.")

    total = db.count_predictions(user["id"])
    if total == 0:
        empty_state("🕘", "Nothing here yet", "Analyze a tweet and it will appear in this list.")
        return

    # ---- Filters ----
    c1, c2, c3 = st.columns([2.2, 1, 1])
    search = c1.text_input("Search tweets", placeholder="🔎  Type a word or phrase...")
    sentiment = c2.selectbox("Sentiment", ["All", config.POSITIVE, config.NEGATIVE])
    show = c3.selectbox("Rows to show", [10, 25, 50, 100, "All"])

    df = db.get_predictions_df(user["id"], search=search, sentiment=sentiment)
    visible = df if show == "All" else df.head(int(show))

    st.caption(f"Showing {len(visible)} of {len(df)} matching predictions ({total} in total)")

    if df.empty:
        empty_state("🔍", "No matches", "Try a different search word or set the filter to All.")
    else:
        for row in visible.itertuples():
            confidence = (
                f" · Confidence {row.confidence * 100:.1f}%" if pd.notna(row.confidence) else ""
            )
            render(
                f"""
                <div class="ts-row">
                    <div>{sentiment_badge(row.sentiment)}</div>
                    <div class="ts-row-main">
                        <div class="ts-row-text">{esc(row.tweet)}</div>
                        <div class="ts-row-meta">🕒 {esc(row.created_display)}{confidence}</div>
                    </div>
                </div>
                """
            )

        export = df[["tweet", "sentiment", "confidence", "created_display"]].rename(
            columns={"created_display": "date_time"}
        )
        st.download_button("⬇️  Download these results (CSV)", export.to_csv(index=False).encode("utf-8"),
                           file_name="tweetsense_history.csv", mime="text/csv", key="download_csv")

    # ---- Clear history (needs confirmation) ----
    st.write("")
    with st.expander("⚠️ Danger zone"):
        if not st.session_state.get("confirm_clear"):
            if st.button("🗑️  Clear my prediction history", key="clear_history_btn"):
                st.session_state["confirm_clear"] = True
                st.rerun()
        else:
            st.warning(f"This will permanently delete all {total} of your predictions. This cannot be undone.")
            yes, no = st.columns(2)
            if yes.button("Yes, delete everything", type="primary", key="confirm_yes"):
                deleted = db.clear_predictions(user["id"])
                st.session_state["confirm_clear"] = False
                st.toast(f"Deleted {deleted} predictions", icon="🗑️")
                st.rerun()
            if no.button("Cancel", key="confirm_no"):
                st.session_state["confirm_clear"] = False
                st.rerun()
