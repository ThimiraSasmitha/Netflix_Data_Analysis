import pandas as pd
import pytest

from data_loader import (
    load_processed_data,
    load_raw_data,
    save_processed_data,
    validate_columns,
)


def test_validate_columns_accepts_complete_dataframe(raw_df):
    validate_columns(raw_df)  # should not raise


def test_validate_columns_names_the_missing_column(raw_df):
    broken = raw_df.drop(columns=["listed_in"])
    with pytest.raises(ValueError, match="listed_in"):
        validate_columns(broken)


def test_load_raw_data_reads_a_valid_csv(raw_df, tmp_path):
    path = tmp_path / "titles.csv"
    raw_df.to_csv(path, index=False)

    loaded = load_raw_data(path)

    assert len(loaded) == len(raw_df)
    assert list(loaded.columns) == list(raw_df.columns)


def test_load_raw_data_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="kaggle"):
        load_raw_data(tmp_path / "does_not_exist.csv")


def test_load_raw_data_rejects_wrong_schema(tmp_path):
    path = tmp_path / "wrong.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required column"):
        load_raw_data(path)


def test_processed_data_round_trip_keeps_dates(clean_df, tmp_path):
    path = tmp_path / "nested" / "clean.csv"  # parent folder is created on save

    save_processed_data(clean_df, path)
    reloaded = load_processed_data(path)

    assert len(reloaded) == len(clean_df)
    assert pd.api.types.is_datetime64_any_dtype(reloaded["date_added"])


def test_load_processed_data_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="main.py"):
        load_processed_data(tmp_path / "nope.csv")