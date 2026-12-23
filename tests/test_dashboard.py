"""
Tests for the Streamlit dashboard: filtering helpers, chart specs and the app itself.

The app tests use Streamlit's headless `AppTest`, which runs app.py like a
browser session would, without needing a browser. They are skipped
automatically when Streamlit is not installed.
"""

from pathlib import Path

import pandas as pd
import pytest

import dashboard_data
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
from data_loader import save_processed_data

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"

