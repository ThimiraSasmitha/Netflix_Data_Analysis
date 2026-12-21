import pandas as pd

import visualizations
from analysis import generate_insights, run_all_analyses
from config import REQUIRED_COLUMNS
from generate_sample_data import generate_sample_data
from visualizations import create_all_plots


# Synthetic data generator
def test_generator_writes_a_csv_with_the_expected_schema(tmp_path):
    path = tmp_path / "out" / "sample.csv"
    df = generate_sample_data(n_rows=100, seed=1, path=path)

    assert path.exists()
    assert list(df.columns) == REQUIRED_COLUMNS
    assert len(df) == 105  # 100 rows + 5 injected duplicates
    assert set(df["type"]) == {"Movie", "TV Show"}


def test_generator_is_reproducible_for_the_same_seed(tmp_path):
    first = generate_sample_data(n_rows=60, seed=7, path=tmp_path / "a.csv")
    second = generate_sample_data(n_rows=60, seed=7, path=tmp_path / "b.csv")
    pd.testing.assert_frame_equal(first, second)


def test_generator_output_changes_with_the_seed(tmp_path):
    first = generate_sample_data(n_rows=60, seed=7, path=tmp_path / "a.csv")
    second = generate_sample_data(n_rows=60, seed=8, path=tmp_path / "b.csv")
    assert not first["title"].equals(second["title"])


def test_generator_injects_realistic_data_problems(sample_raw):
    assert sample_raw["director"].isna().any()
    assert sample_raw["country"].isna().any()
    assert sample_raw["rating"].str.contains("min", na=False).sum() == 3
    assert sample_raw["show_id"].duplicated().sum() == 5


# End to end
def test_full_pipeline_produces_insights_and_all_charts(sample_clean, tmp_path, monkeypatch):
    # send charts to a temporary folder instead of the real outputs/figures
    monkeypatch.setattr(visualizations, "FIGURES_DIR", tmp_path)

    tables = run_all_analyses(sample_clean)
    insights = generate_insights(sample_clean, tables)
    figures = create_all_plots(sample_clean, tables)

    assert len(insights) >= 8
    assert len(figures) == 15, "every chart should render without errors"
    assert all(path.exists() and path.stat().st_size > 0 for path in figures)