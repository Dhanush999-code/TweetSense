"""
utils/charts.py - Plotly chart builders.

Every function takes the DataFrame returned by
database.get_predictions_df() - i.e. REAL stored predictions, never fake data.
"""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config

GREEN = "#22c55e"
RED = "#ef4444"
BLUE = "#3b82f6"
PURPLE = "#8b5cf6"
TEXT = "#cbd5e1"
GRID = "rgba(148,163,184,0.12)"
COLORS = {config.POSITIVE: GREEN, config.NEGATIVE: RED}


def _theme(fig, height=340, legend=True):
    """Apply the shared dark, transparent look to a figure."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter, sans-serif"),
        margin=dict(l=10, r=10, t=30, b=10),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#111936", font_color="#fff", bordercolor=PURPLE),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def _counts(df):
    """Counts for both sentiments (zero if missing), in a fixed order."""
    vc = df["sentiment"].value_counts()
    return [int(vc.get(config.POSITIVE, 0)), int(vc.get(config.NEGATIVE, 0))]


def donut_chart(df, height=320):
    pos, neg = _counts(df)
    fig = go.Figure(
        go.Pie(
            labels=[config.POSITIVE, config.NEGATIVE],
            values=[pos, neg],
            hole=0.62,
            marker=dict(colors=[GREEN, RED], line=dict(color="#0b1020", width=3)),
            textinfo="percent",
            hovertemplate="%{label}: %{value} predictions (%{percent})<extra></extra>",
            sort=False,
        )
    )
    fig.add_annotation(
        text=f"<b>{pos + neg}</b><br><span style='font-size:12px'>predictions</span>",
        showarrow=False, font=dict(size=22, color="#fff"),
    )
    return _theme(fig, height)


def bar_chart(df, height=320):
    pos, neg = _counts(df)
    fig = go.Figure(
        go.Bar(
            x=[config.POSITIVE, config.NEGATIVE],
            y=[pos, neg],
            marker=dict(color=[GREEN, RED], cornerradius=8),
            text=[pos, neg],
            textposition="outside",
            hovertemplate="%{x}: %{y} predictions<extra></extra>",
        )
    )
    fig.update_yaxes(title="Number of predictions", rangemode="tozero", dtick=None)
    return _theme(fig, height, legend=False)


def predictions_over_time(df, height=340):
    """Daily prediction counts (bars) plus the running total (line)."""
    daily = df.groupby(df["created_local"].dt.floor("D")).size().sort_index()
    cumulative = daily.cumsum()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(
        x=daily.index, y=daily.values, name="Predictions per day",
        marker=dict(color=BLUE, opacity=0.75, cornerradius=6),
        hovertemplate="%{x|%d %b %Y}: %{y} predictions<extra></extra>",
    )
    fig.add_scatter(
        x=cumulative.index, y=cumulative.values, name="Total so far",
        mode="lines+markers", line=dict(color=PURPLE, width=3), marker=dict(size=8),
        hovertemplate="%{x|%d %b %Y}: %{y} in total<extra></extra>", secondary_y=True,
    )
    fig.update_yaxes(title_text="Per day", rangemode="tozero", secondary_y=False)
    fig.update_yaxes(title_text="Total", rangemode="tozero", showgrid=False, secondary_y=True)
    fig.update_xaxes(type="date")
    return _theme(fig, height)


def daily_sentiment_trend(df, height=340):
    """Stacked daily bars: how many Positive vs Negative predictions each day."""
    grouped = (
        df.assign(day=df["created_local"].dt.floor("D"))
        .groupby(["day", "sentiment"]).size().unstack(fill_value=0)
    )
    fig = go.Figure()
    for label in (config.POSITIVE, config.NEGATIVE):
        values = grouped[label] if label in grouped.columns else pd.Series(0, index=grouped.index)
        fig.add_bar(
            x=grouped.index, y=values, name=label, marker=dict(color=COLORS[label]),
            hovertemplate="%{x|%d %b %Y}: %{y} " + label.lower() + "<extra></extra>",
        )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Predictions", rangemode="tozero")
    fig.update_xaxes(type="date")
    return _theme(fig, height)


def recent_probability_trend(df, last_n=30, height=340):
    """
    P(Positive) for the most recent predictions, oldest -> newest.
    Points above the dashed 50% line were classified Positive.
    Returns None if no probabilities were stored.
    """
    recent = df.dropna(subset=["prob_positive"]).head(last_n).iloc[::-1]
    if recent.empty:
        return None

    fig = go.Figure()
    fig.add_hline(y=50, line_dash="dash", line_color="rgba(148,163,184,0.5)",
                  annotation_text="50% decision line", annotation_font_color=TEXT)
    fig.add_scatter(
        x=list(range(1, len(recent) + 1)),
        y=(recent["prob_positive"] * 100).round(1),
        mode="lines+markers",
        line=dict(color=BLUE, width=2),
        marker=dict(size=10, color=[COLORS[s] for s in recent["sentiment"]],
                    line=dict(color="#0b1020", width=2)),
        customdata=recent["created_display"],
        hovertemplate="Prediction #%{x}<br>P(Positive): %{y}%<br>%{customdata}<extra></extra>",
        name="P(Positive)",
    )
    fig.update_xaxes(title=f"Last {len(recent)} predictions (oldest → newest)", dtick=1 if len(recent) <= 15 else None)
    fig.update_yaxes(title="P(Positive) %", range=[0, 100])
    return _theme(fig, height, legend=False)
