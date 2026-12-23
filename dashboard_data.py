"""
Data helpers for the Streamlit dashboard: loading and filtering.

These functions contain no Streamlit code, so they can be unit-tested and
reused outside the app.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from analysis import explode_multivalue
from config import PROCESSED_DATA_PATH, RATING_GROUP_ORDER, RAW_DATA_PATH
from data_cleaning import clean_data
from data_loader import load_processed_data, load_raw_data
from generate_sample_data import generate_sample_data

# Columns searched by the "Explore titles" box
SEARCH_COLUMNS = ["title", "cast", "director", "listed_in", "description"]


# Loading
def real_data_available() -> bool:
    """True if either the cleaned CSV or the raw Kaggle CSV is on disk."""
    return PROCESSED_DATA_PATH.exists() or RAW_DATA_PATH.exists()


def load_real_data() -> pd.DataFrame:
    """
    Load the real dataset. Prefers the cleaned CSV written by `main.py`;
    falls back to cleaning the raw Kaggle file on the fly.
    """
    if PROCESSED_DATA_PATH.exists():
        df = load_processed_data(PROCESSED_DATA_PATH)
    elif RAW_DATA_PATH.exists():
        df = clean_data(load_raw_data(RAW_DATA_PATH))
    else:
        raise FileNotFoundError(
            "No data found. Download netflix_titles.csv into data/raw/ "
            "and run `python main.py`."
        )
    # empty descriptions are written as blanks in the CSV and read back as NaN
    df["description"] = df["description"].fillna("")
    return df


def load_demo_data(n_rows: int = 2000) -> pd.DataFrame:
    """Create and clean SYNTHETIC data so the app works without the dataset."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "demo.csv"
        generate_sample_data(n_rows=n_rows, path=path)
        return clean_data(load_raw_data(path))


# Filter options
def filter_options(df: pd.DataFrame) -> dict:
    """Everything the sidebar needs to build its widgets."""
    years = df["release_year"].dropna().astype(int)
    groups_present = set(df["rating_group"].dropna())
    return {
        "types": sorted(df["type"].dropna().unique()),
        "year_min": int(years.min()),
        "year_max": int(years.max()),
        "rating_groups": [g for g in RATING_GROUP_ORDER if g in groups_present],
        # most frequent first, so the dropdowns open with the popular choices
        "countries": list(explode_multivalue(df, "country")["country"].value_counts().index),
        "genres": list(explode_multivalue(df, "listed_in")["listed_in"].value_counts().index),
    }


def distinct_countries(df: pd.DataFrame) -> int:
    """
    Number of different countries listed anywhere in the catalog.

    Counts every country of a co-production (not just the first one) and
    ignores the 'Unknown' placeholder.
    """
    return int(explode_multivalue(df, "country")["country"].nunique())


# Filtering and search
def _contains_any(series: pd.Series, selected: Sequence[str]) -> pd.Series:
    """True where a comma-separated cell contains at least one selected value."""
    wanted = set(selected)
    flags = [
        any(part.strip() in wanted for part in str(cell).split(","))
        for cell in series.fillna("")
    ]
    return pd.Series(flags, index=series.index)


def apply_filters(
    df: pd.DataFrame,
    types: Sequence[str] = (),
    release_years: tuple[int, int] | None = None,
    rating_groups: Sequence[str] = (),
    countries: Sequence[str] = (),
    genres: Sequence[str] = (),
) -> pd.DataFrame:
    """
    Filter the catalog. An empty selection means "don't filter on this", which
    matches how multiselect widgets behave when nothing is picked.
    """
    mask = pd.Series(True, index=df.index)

    if types:
        mask &= df["type"].isin(types)
    if release_years is not None:
        low, high = release_years
        mask &= df["release_year"].between(low, high)
    if rating_groups:
        mask &= df["rating_group"].isin(rating_groups)
    if countries:
        mask &= _contains_any(df["country"], countries)
    if genres:
        mask &= _contains_any(df["listed_in"], genres)

    return df[mask]


def search_titles(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Case-insensitive substring search across title, cast, director, genre and plot."""
    query = query.strip().lower()
    if not query:
        return df

    haystack = pd.Series("", index=df.index, dtype="object")
    for column in SEARCH_COLUMNS:
        haystack = haystack + " | " + df[column].fillna("").astype(str)

    return df[haystack.str.lower().str.contains(query, regex=False)]
