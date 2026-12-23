"""
Interactive Altair charts for the Streamlit dashboard.

Each function takes one of the result tables from `analysis.py` (or the
cleaned dataframe) and returns an `altair.Chart` with tooltips.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

from config import NETFLIX_BLACK, NETFLIX_RED, TYPE_COLORS

TYPE_SCALE = alt.Scale(domain=list(TYPE_COLORS), range=list(TYPE_COLORS.values()))
TYPE_COLOR = alt.Color("type:N", scale=TYPE_SCALE, legend=alt.Legend(title=None, orient="top"))
CHART_HEIGHT = 320

def _prep(df: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas string/nullable dtypes to plain ones that Altair serialises safely."""
    df = df.copy()
    for column in df.columns:
        if pd.api.types.is_string_dtype(df[column]):
            df[column] = df[column].astype(object)
        elif pd.api.types.is_extension_array_dtype(df[column]):
            df[column] = df[column].astype(float)
    return df

def _long_by_type(table: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """Reshape a (label x type) table into long format: label, type, titles."""
    data = table.rename_axis(columns=None)
    data = data.drop(columns=["Total"], errors="ignore")
    data = data.reset_index().rename(columns={data.index.name or "index": id_col})
    return _prep(data.melt(id_vars=id_col, var_name="type", value_name="titles"))

# Overview
def additions_chart(yearly: pd.DataFrame) -> alt.Chart:
    """Stacked columns: titles added per year, split by type."""
    long = _long_by_type(yearly, "year_added")
    return (
        alt.Chart(long)
        .mark_bar()
        .encode(
            x=alt.X("year_added:O", title="Year added", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("titles:Q", title="Titles added"),
            color=TYPE_COLOR,
            tooltip=[
                alt.Tooltip("year_added:O", title="Year"),
                alt.Tooltip("type:N", title="Type"),
                alt.Tooltip("titles:Q", title="Titles"),
            ],
        )
        .properties(height=CHART_HEIGHT)
    )

def type_donut(type_dist: pd.DataFrame) -> alt.Chart:
    """Donut chart of Movies vs TV Shows."""
    return (
        alt.Chart(_prep(type_dist))
        .mark_arc(innerRadius=60)
        .encode(
            theta=alt.Theta("count:Q"),
            color=TYPE_COLOR,
            tooltip=[
                alt.Tooltip("type:N", title="Type"),
                alt.Tooltip("count:Q", title="Titles", format=","),
                alt.Tooltip("percentage:Q", title="Share (%)"),
            ],
        )
        .properties(height=250)
    )

def rating_groups_chart(table: pd.DataFrame) -> alt.Chart:
    """Audience groups (Kids ... Adults), split by type, in a logical order."""
    long = _long_by_type(table, "rating_group")
    return (
        alt.Chart(long)
        .mark_bar()
        .encode(
            x=alt.X("rating_group:N", title=None, sort=list(table.index), axis=alt.Axis(labelAngle=0)),
            y=alt.Y("titles:Q", title="Titles"),
            color=TYPE_COLOR,
            tooltip=[
                alt.Tooltip("rating_group:N", title="Audience"),
                alt.Tooltip("type:N", title="Type"),
                alt.Tooltip("titles:Q", title="Titles"),
            ],
        )
        .properties(height=250)
    )

def release_decades_chart(table: pd.DataFrame) -> alt.Chart:
    """How old is the catalog? Titles per release decade."""
    long = _long_by_type(table, "release_decade")
    return (
        alt.Chart(long)
        .mark_bar()
        .encode(
            x=alt.X("release_decade:O", title="Release decade", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("titles:Q", title="Titles"),
            color=TYPE_COLOR,
            tooltip=[
                alt.Tooltip("release_decade:O", title="Decade"),
                alt.Tooltip("type:N", title="Type"),
                alt.Tooltip("titles:Q", title="Titles"),
            ],
        )
        .properties(height=250)
    )

# Countries, Genres, People
def top_bar_chart(table: pd.DataFrame, label_col: str, color: str = NETFLIX_RED) -> alt.Chart:
    """Horizontal bars for a 'top N' table with columns [label_col, count]."""
    height = max(120, 28 * len(table) + 30)
    return (
        alt.Chart(_prep(table))
        .mark_bar(color=color)
        .encode(
            x=alt.X("count:Q", title="Titles"),
            y=alt.Y(f"{label_col}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            tooltip=[
                alt.Tooltip(f"{label_col}:N", title="Name"),
                alt.Tooltip("count:Q", title="Titles"),
            ],
        )
        .properties(height=height)
    )

def country_mix_chart(mix: pd.DataFrame) -> alt.Chart:
    """Top countries, each bar split into Movies and TV Shows."""
    long = _long_by_type(mix, "country")
    order = list(mix.sum(axis=1).sort_values(ascending=False).index)
    return (
        alt.Chart(long)
        .mark_bar()
        .encode(
            x=alt.X("titles:Q", title="Titles"),
            y=alt.Y("country:N", sort=order, title=None, axis=alt.Axis(labelLimit=200)),
            color=TYPE_COLOR,
            tooltip=[
                alt.Tooltip("country:N", title="Country"),
                alt.Tooltip("type:N", title="Type"),
                alt.Tooltip("titles:Q", title="Titles"),
            ],
        )
        .properties(height=max(120, 28 * len(mix) + 30))
    )

def genre_trend_chart(trend: pd.DataFrame) -> alt.Chart:
    """Lines: titles added per year for the most common genres."""
    long = _prep(
        trend.rename_axis(columns=None)
        .reset_index()
        .melt(id_vars="year_added", var_name="genre", value_name="titles")
    )
    return (
        alt.Chart(long)
        .mark_line(point=True)
        .encode(
            x=alt.X("year_added:O", title="Year added", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("titles:Q", title="Titles added"),
            color=alt.Color("genre:N", legend=alt.Legend(title=None, orient="top")),
            tooltip=[
                alt.Tooltip("year_added:O", title="Year"),
                alt.Tooltip("genre:N", title="Genre"),
                alt.Tooltip("titles:Q", title="Titles"),
            ],
        )
        .properties(height=CHART_HEIGHT)
    )

# Durations
def movie_runtime_chart(df: pd.DataFrame) -> alt.Chart:
    """Histogram of movie runtimes with a median rule."""
    minutes = _prep(
        df.loc[df["type"] == "Movie", ["duration_minutes"]].dropna().astype(float)
    )
    bars = (
        alt.Chart(minutes)
        .mark_bar(color=NETFLIX_RED)
        .encode(
            x=alt.X("duration_minutes:Q", bin=alt.Bin(maxbins=30), title="Minutes"),
            y=alt.Y("count():Q", title="Movies"),
        )
    )
    median = (
        alt.Chart(pd.DataFrame({"median": [float(minutes["duration_minutes"].median())]}))
        .mark_rule(color=NETFLIX_BLACK, strokeDash=[6, 4], size=2)
        .encode(x="median:Q", tooltip=[alt.Tooltip("median:Q", title="Median (min)", format=".0f")])
    )
    return (bars + median).properties(height=250)

def tv_seasons_chart(df: pd.DataFrame, cap: int = 8) -> alt.Chart:
    """How many seasons do TV shows have? (cap and above are grouped)"""
    seasons = df.loc[df["type"] == "TV Show", "num_seasons"].dropna().astype(int).clip(upper=cap)
    counts = seasons.value_counts().sort_index().rename_axis("seasons").reset_index(name="shows")
    counts["label"] = [f"{s}+" if s == cap else str(s) for s in counts["seasons"]]
    return (
        alt.Chart(_prep(counts))
        .mark_bar(color=TYPE_COLORS["TV Show"])
        .encode(
            x=alt.X("label:N", sort=list(counts["label"]), title="Seasons", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("shows:Q", title="TV shows"),
            tooltip=[alt.Tooltip("label:N", title="Seasons"), alt.Tooltip("shows:Q", title="TV shows")],
        )
        .properties(height=250)
    )
