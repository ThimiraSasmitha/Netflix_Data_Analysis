import pandas as pd

from data_cleaning import clean_data


def _row(df: pd.DataFrame, title: str) -> pd.Series:
    """Return the single cleaned row with the given title."""
    matches = df[df["title"] == title]
    assert len(matches) == 1, f"expected exactly one '{title}' row, found {len(matches)}"
    return matches.iloc[0]


# Row-level cleaning
def test_duplicates_and_untitled_rows_are_removed(clean_df):
    assert len(clean_df) == 5
    assert clean_df["show_id"].is_unique
    assert clean_df["title"].is_unique
    assert clean_df["title"].notna().all()


def test_input_dataframe_is_not_modified(raw_df):
    before = raw_df.copy(deep=True)
    clean_data(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


# Dates
def test_date_with_leading_space_is_parsed(clean_df):
    alpha = _row(clean_df, "Alpha")
    assert alpha["date_added"] == pd.Timestamp("2021-09-25")
    assert alpha["year_added"] == 2021
    assert alpha["month_added"] == 9
    assert alpha["month_name_added"] == "September"


def test_missing_date_becomes_missing_calendar_features(clean_df):
    delta = _row(clean_df, "Delta")
    assert pd.isna(delta["date_added"])
    assert pd.isna(delta["year_added"])
    assert pd.isna(delta["release_lag_years"])


def test_release_lag_is_year_added_minus_release_year(clean_df):
    assert _row(clean_df, "Alpha")["release_lag_years"] == 1  # 2021 - 2020
    assert _row(clean_df, "Beta")["release_lag_years"] == 1   # 2019 - 2018


def test_negative_release_lag_is_discarded(clean_df):
    # Epsilon was added in 2017 but lists a 2018 release year
    assert pd.isna(_row(clean_df, "Epsilon")["release_lag_years"])


# Duration
def test_movie_duration_goes_to_minutes_column(clean_df):
    alpha = _row(clean_df, "Alpha")
    assert alpha["duration_minutes"] == 90
    assert pd.isna(alpha["num_seasons"])


def test_tv_duration_goes_to_seasons_column(clean_df):
    beta = _row(clean_df, "Beta")
    assert beta["num_seasons"] == 3
    assert pd.isna(beta["duration_minutes"])
    assert _row(clean_df, "Epsilon")["num_seasons"] == 1  # singular "1 Season"


def test_runtime_stored_in_rating_column_is_moved_back(clean_df):
    gamma = _row(clean_df, "Gamma")
    assert gamma["duration_minutes"] == 74
    assert gamma["rating"] == "Unknown"
    assert gamma["rating_group"] == "Unrated"


# Missing values and derived columns
def test_missing_categoricals_are_labelled_unknown(clean_df):
    assert _row(clean_df, "Beta")["director"] == "Unknown"
    assert _row(clean_df, "Gamma")["cast"] == "Unknown"
    assert _row(clean_df, "Gamma")["country"] == "Unknown"


def test_no_missing_values_remain_in_categorical_columns(clean_df):
    for col in ["director", "cast", "country", "rating", "listed_in", "description"]:
        assert clean_df[col].notna().all(), f"{col} still has missing values"


def test_rating_groups(clean_df):
    assert _row(clean_df, "Alpha")["rating_group"] == "Adults"    # TV-MA
    assert _row(clean_df, "Beta")["rating_group"] == "Teens"      # TV-14
    assert _row(clean_df, "Delta")["rating_group"] == "Adults"    # R
    assert _row(clean_df, "Epsilon")["rating_group"] == "Kids"    # TV-Y


def test_primary_country_and_genre_use_the_first_listed_value(clean_df):
    alpha = _row(clean_df, "Alpha")
    assert alpha["primary_country"] == "United States"
    assert alpha["primary_genre"] == "Dramas"
    assert alpha["num_genres"] == 2


def test_clean_data_works_on_larger_synthetic_data(sample_raw, sample_clean):
    # 5 duplicates were injected by the generator and must be removed
    assert len(sample_clean) == len(sample_raw) - 5
    assert sample_clean["show_id"].is_unique
    # the 3 injected "runtime in rating column" rows must have been repaired
    assert not sample_clean["rating"].str.contains("min", case=False).any()