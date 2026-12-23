"""
Netflix Data Explorer - an interactive Streamlit dashboard.

Run it from the project folder:

    streamlit run app.py

It reads the data produced by `python main.py` (data/processed/netflix_clean.csv),
or cleans data/raw/netflix_titles.csv on the fly. With neither present it falls
back to synthetic demo data.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import dashboard_charts as charts
from analysis import (
    country_content_mix,
    genre_trend_over_time,
    rating_group_distribution,
    release_decade_distribution,
    titles_added_per_year,
    top_values,
    type_distribution,
)
from dashboard_data import (
    apply_filters,
    filter_options,
    load_demo_data,
    load_real_data,
    real_data_available,
    search_titles,
)
from recommender import ContentRecommender

st.set_page_config(page_title="Netflix Data Explorer", page_icon="🎬", layout="wide")

TABLE_COLUMNS = [
    "title", "type", "release_year", "country", "listed_in", "rating", "duration", "director",
]

# Cached loaders
@st.cache_data(show_spinner="Loading data...")
def load_data(use_demo: bool) -> pd.DataFrame:
    return load_demo_data() if use_demo else load_real_data()


@st.cache_resource(show_spinner="Building the recommender (first time only)...")
def get_recommender(_df: pd.DataFrame, data_key: str) -> ContentRecommender:
    return ContentRecommender(_df).fit()

# Header and data source
st.title("🎬 Netflix Data Explorer")
st.caption("Explore the Netflix catalog: filter it, chart it, search it and find similar titles.")

real_available = real_data_available()
use_demo = st.sidebar.toggle(
    "Use synthetic demo data",
    value=not real_available,
    key="use_demo",
    help="Randomly generated titles for trying the app without the Kaggle dataset.",
)

if not real_available and not use_demo:
    st.info(
        "No dataset found. Download `netflix_titles.csv` from Kaggle into `data/raw/` "
        "and run `python main.py`, or switch on **Use synthetic demo data** in the sidebar."
    )
    st.stop()

if use_demo:
    st.warning("You are viewing **synthetic demo data**. These results say nothing about the real Netflix catalog.")

df = load_data(use_demo)
options = filter_options(df)
