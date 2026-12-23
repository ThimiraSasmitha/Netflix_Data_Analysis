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

