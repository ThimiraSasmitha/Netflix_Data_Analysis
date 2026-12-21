import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import REQUIRED_COLUMNS  
from data_cleaning import clean_data  
from generate_sample_data import generate_sample_data 


def _make_raw_dataframe() -> pd.DataFrame:
    rows = [
        ("s1", "Movie", "Alpha", "Dir One", "Actor A, Actor B", "United States, India",
         " September 25, 2021", 2020, "TV-MA", "90 min", "Dramas, Comedies",
         "A drama about love and family."),
        ("s2", "TV Show", "Beta", None, "Actor A", "Japan",
         "January 1, 2019", 2018, "TV-14", "3 Seasons",
         "Anime Series, International TV Shows", "A samurai fights a rival."),
        ("s3", "Movie", "Gamma", "Dir One", None, None,
         "March 5, 2020", 2019, "74 min", None, "Documentaries",
         "An investigation into a true story."),
        ("s1", "Movie", "Alpha", "Dir One", "Actor A, Actor B", "United States, India",
         " September 25, 2021", 2020, "TV-MA", "90 min", "Dramas, Comedies",
         "A drama about love and family."),
        ("s9", "Movie", "Alpha", "Dir One", "Actor A, Actor B", "United States, India",
         "September 25, 2021", 2020, "TV-MA", "90 min", "Dramas, Comedies",
         "A drama about love and family."),
        ("s6", "Movie", "Delta", "Dir Two", "Actor C", "Canada",
         None, 2015, "R", "120 min", "Dramas",
         "A retired detective returns home."),
        ("s7", "TV Show", "Epsilon", None, "Actor A, Actor C", "United Kingdom",
         "June 10, 2017", 2018, "TV-Y", "1 Season", "Kids' TV",
         "A puppy learns about friendship."),
        ("s8", "Movie", None, None, None, None,
         "May 1, 2018", 2018, "PG", "100 min", "Dramas", "A film without a title."),
    ]
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return _make_raw_dataframe()


@pytest.fixture
def clean_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    return clean_data(raw_df)


@pytest.fixture(scope="session")
def sample_raw(tmp_path_factory) -> pd.DataFrame:
    """300 synthetic titles (+5 injected duplicates), read back from CSV."""
    path = tmp_path_factory.mktemp("sample") / "sample.csv"
    generate_sample_data(n_rows=300, seed=123, path=path)
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def sample_clean(sample_raw: pd.DataFrame) -> pd.DataFrame:
    return clean_data(sample_raw)