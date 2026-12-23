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

