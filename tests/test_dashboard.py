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
    distinct_countries,
    filter_options,
    load_demo_data,
    load_real_data,
    real_data_available,
    search_titles,
)
from data_loader import save_processed_data

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


# filter_options
def test_filter_options_describe_the_catalog(clean_df):
    options = filter_options(clean_df)

    assert options["types"] == ["Movie", "TV Show"]
    assert (options["year_min"], options["year_max"]) == (2015, 2020)
    assert options["rating_groups"] == ["Kids", "Teens", "Adults", "Unrated"]  # ordered, no 'Older Kids'
    assert set(options["countries"]) == {"United States", "India", "Japan", "Canada", "United Kingdom"}
    assert "Unknown" not in options["countries"]
    assert "Dramas" in options["genres"]


# distinct_countries
def test_distinct_countries_counts_every_country_of_a_co_production(clean_df):
    alpha = clean_df[clean_df["title"] == "Alpha"]  # "United States, India"
    assert distinct_countries(alpha) == 2


def test_distinct_countries_ignores_unknown(clean_df):
    gamma = clean_df[clean_df["title"] == "Gamma"]  # country is 'Unknown'
    assert distinct_countries(gamma) == 0
    assert distinct_countries(clean_df) == 5  # US, India, Japan, Canada, UK


# apply_filters
def test_no_filters_returns_everything(clean_df):
    assert len(apply_filters(clean_df)) == len(clean_df)


def test_type_filter(clean_df):
    assert set(apply_filters(clean_df, types=["Movie"])["title"]) == {"Alpha", "Gamma", "Delta"}


def test_release_year_filter_is_inclusive(clean_df):
    result = apply_filters(clean_df, release_years=(2018, 2020))
    assert set(result["title"]) == {"Alpha", "Beta", "Gamma", "Epsilon"}  # Delta is 2015


def test_audience_filter(clean_df):
    assert set(apply_filters(clean_df, rating_groups=["Adults"])["title"]) == {"Alpha", "Delta"}


def test_country_filter_matches_titles_with_several_countries(clean_df):
    # Alpha lists "United States, India"
    assert set(apply_filters(clean_df, countries=["India"])["title"]) == {"Alpha"}
    assert set(apply_filters(clean_df, countries=["India", "Japan"])["title"]) == {"Alpha", "Beta"}


def test_genre_filter_matches_titles_with_several_genres(clean_df):
    assert set(apply_filters(clean_df, genres=["Dramas"])["title"]) == {"Alpha", "Delta"}
    assert set(apply_filters(clean_df, genres=["Comedies"])["title"]) == {"Alpha"}


def test_filters_combine_with_and(clean_df):
    result = apply_filters(clean_df, types=["Movie"], countries=["Canada"], genres=["Dramas"])
    assert list(result["title"]) == ["Delta"]


def test_filters_can_produce_an_empty_result(clean_df):
    assert apply_filters(clean_df, types=["Movie"], genres=["Anime Series"]).empty


# search_titles
def test_search_matches_plot_text_case_insensitively(clean_df):
    assert list(search_titles(clean_df, "SAMURAI")["title"]) == ["Beta"]


def test_search_matches_cast_names(clean_df):
    assert set(search_titles(clean_df, "actor c")["title"]) == {"Delta", "Epsilon"}


def test_empty_or_blank_query_returns_everything(clean_df):
    assert len(search_titles(clean_df, "")) == len(clean_df)
    assert len(search_titles(clean_df, "   ")) == len(clean_df)


def test_search_treats_special_characters_literally(clean_df):
    assert search_titles(clean_df, "(").empty  # would raise if used as a regex
    assert search_titles(clean_df, "no such title").empty


# Data loading
def test_demo_data_is_clean_and_sized_as_requested():
    demo = load_demo_data(n_rows=50)
    assert len(demo) == 50  # the 5 injected duplicates are cleaned away
    assert "rating_group" in demo.columns


def test_real_data_availability_follows_the_files_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_data, "PROCESSED_DATA_PATH", tmp_path / "clean.csv")
    monkeypatch.setattr(dashboard_data, "RAW_DATA_PATH", tmp_path / "raw.csv")
    assert not real_data_available()

    (tmp_path / "clean.csv").write_text("x")
    assert real_data_available()


def test_load_real_data_prefers_the_processed_csv(clean_df, tmp_path, monkeypatch):
    processed = tmp_path / "clean.csv"
    save_processed_data(clean_df, processed)
    monkeypatch.setattr(dashboard_data, "PROCESSED_DATA_PATH", processed)
    monkeypatch.setattr(dashboard_data, "RAW_DATA_PATH", tmp_path / "missing.csv")

    loaded = load_real_data()

    assert len(loaded) == len(clean_df)
    assert loaded["description"].notna().all()


def test_load_real_data_without_any_file_gives_helpful_error(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_data, "PROCESSED_DATA_PATH", tmp_path / "a.csv")
    monkeypatch.setattr(dashboard_data, "RAW_DATA_PATH", tmp_path / "b.csv")
    with pytest.raises(FileNotFoundError, match="main.py"):
        load_real_data()


# Chart specs
def _chart_builders(df):
    """Every dashboard chart, built from the real analysis tables."""
    import dashboard_charts as charts

    return {
        "additions": lambda: charts.additions_chart(titles_added_per_year(df)),
        "donut": lambda: charts.type_donut(type_distribution(df)),
        "audience": lambda: charts.rating_groups_chart(rating_group_distribution(df)),
        "decades": lambda: charts.release_decades_chart(release_decade_distribution(df)),
        "country mix": lambda: charts.country_mix_chart(country_content_mix(df)),
        "top genres": lambda: charts.top_bar_chart(top_values(df, "listed_in"), "listed_in"),
        "top actors": lambda: charts.top_bar_chart(top_values(df, "cast"), "cast"),
        "genre trend": lambda: charts.genre_trend_chart(genre_trend_over_time(df)),
        "runtimes": lambda: charts.movie_runtime_chart(df),
        "seasons": lambda: charts.tv_seasons_chart(df),
    }


@pytest.mark.parametrize("data_fixture", ["clean_df", "sample_clean"])
def test_every_chart_builds_a_valid_vega_lite_spec(data_fixture, request):
    pytest.importorskip("altair")
    df = request.getfixturevalue(data_fixture)

    for name, build in _chart_builders(df).items():
        spec = build().to_dict()  # raises if the spec or its data are invalid
        assert spec, f"chart '{name}' produced an empty spec"


def _movies(minutes) -> pd.DataFrame:
    return pd.DataFrame({"type": "Movie", "duration_minutes": [float(m) for m in minutes]})


def _records(spec: dict, key: str) -> list[dict]:
    """The embedded data table of a chart spec that has a column called `key`."""
    return next(rows for rows in spec["datasets"].values() if rows and key in rows[0])


def test_runtime_histogram_uses_fixed_five_minute_bins():
    import dashboard_charts as charts

    bins = _records(charts.movie_runtime_chart(_movies([90, 95, 100, 120])).to_dict(), "movies")

    widths = {row["end"] - row["start"] for row in bins}
    assert widths == {charts.RUNTIME_BIN_MINUTES}
    assert (bins[0]["start"], bins[-1]["end"]) == charts.RUNTIME_RANGE
    assert sum(row["movies"] for row in bins) == 4


def test_runtime_histogram_bars_start_at_zero():
    import dashboard_charts as charts

    bars = charts.movie_runtime_chart(_movies([90, 100])).to_dict()["layer"][0]
    assert bars["encoding"]["y2"] == {"datum": 0}  # without it the bars float


def test_runtime_median_uses_every_movie_including_outliers():
    import dashboard_charts as charts

    spec = charts.movie_runtime_chart(_movies([60, 100, 400])).to_dict()  # 400 is off the axis
    assert _records(spec, "median")[0]["median"] == 100  # not 80, the median of the plotted ones


def test_movies_outside_the_runtime_range_are_counted():
    import dashboard_charts as charts

    assert charts.movies_outside_runtime_range(_movies([3, 90, 100, 312])) == 2
    assert charts.movies_outside_runtime_range(_movies([90, 100])) == 0


def test_runtime_chart_handles_more_rows_than_altairs_5000_row_limit():
    import dashboard_charts as charts

    big = _movies([100] * 6000)  # the real dataset has ~6,100 movies
    assert charts.movie_runtime_chart(big).to_dict()  # raises MaxRowsError if raw rows are shipped


def test_donut_prints_the_percentage_on_each_slice(clean_df):
    import dashboard_charts as charts

    spec = charts.type_donut(type_distribution(clean_df)).to_dict()

    assert sorted(row["label"] for row in _records(spec, "label")) == ["40.0%", "60.0%"]
    label_layer = spec["layer"][1]
    assert label_layer["mark"]["type"] == "text"
    assert label_layer["encoding"]["color"] == {"value": "white"}  # else labels match their slice


@pytest.mark.parametrize("data_fixture", ["clean_df", "sample_clean"])
def test_dashboard_charts_avoid_the_dim_grey_that_vanishes_on_dark_backgrounds(data_fixture, request):
    import json

    pytest.importorskip("altair")
    df = request.getfixturevalue(data_fixture)

    for name, build in _chart_builders(df).items():
        assert "#564D4D" not in json.dumps(build().to_dict()), f"chart '{name}' uses the dim grey"


# The app itself (headless)
@pytest.fixture
def run_app(monkeypatch):
    """Return a function that starts the app on synthetic data and runs it once."""
    pytest.importorskip("streamlit")
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.setattr(dashboard_data, "real_data_available", lambda: False)

    def _start() -> "AppTest":
        app = AppTest.from_file(str(APP_PATH), default_timeout=120)
        app.run()
        return app

    return _start


def _count_line(app) -> str:
    return next(m.value for m in app.markdown if "match the filters" in m.value)


def test_app_starts_without_errors_and_shows_the_demo_banner(run_app):
    app = run_app()

    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "📊 Overview", "🌍 Countries & genres", "👥 People", "🔎 Explore titles", "🎯 Recommender",
    ]
    assert any("synthetic" in warning.value for warning in app.warning)
    assert dict((m.label, m.value) for m in app.metric)["Titles"] == "2,000"


def test_type_filter_updates_the_numbers(run_app):
    app = run_app()
    app.multiselect(key="types").set_value(["Movie"]).run()

    assert not app.exception
    assert dict((m.label, m.value) for m in app.metric)["TV shows"] == "0"
    assert "2,000** of 2,000" not in _count_line(app)


def test_filters_that_match_nothing_show_a_warning_instead_of_crashing(run_app):
    app = run_app()
    app.multiselect(key="genres").set_value(["Anime Features"])
    app.multiselect(key="countries").set_value(["Egypt"])
    app.multiselect(key="rating_groups").set_value(["Kids"])
    app.slider(key="release_years").set_value((1950, 1951))
    app.run()

    assert not app.exception
    assert any("No titles match" in warning.value for warning in app.warning)
    # the page must stop after the warning instead of drawing empty charts
    assert not app.metric
    assert not app.tabs


def test_a_single_matching_title_still_renders_every_chart(run_app):
    app = run_app()
    app.multiselect(key="countries").set_value(["Egypt"])
    app.multiselect(key="genres").set_value(["Horror Movies"])
    app.run()

    assert not app.exception
    assert _count_line(app).startswith("**1** of")


def test_search_box_narrows_the_results_table(run_app):
    app = run_app()
    app.text_input(key="query").set_value("detective").run()

    assert not app.exception
    caption = next(c.value for c in app.caption if c.value.endswith(" titles"))
    assert 0 < int(caption.split()[0].replace(",", "")) < 2000


def test_recommender_tab_returns_the_requested_number_of_titles(run_app):
    app = run_app()
    title = app.selectbox(key="rec_title").options[0]
    app.selectbox(key="rec_title").set_value(title)
    app.slider(key="rec_n").set_value(5)
    app.run()

    assert not app.exception
    recs = next(d.value for d in app.dataframe if "similarity" in d.value.columns)
    assert len(recs) == 5
    assert title not in set(recs["title"])


def test_app_copes_with_titles_that_have_no_date_added(run_app, sample_clean, monkeypatch):
    undated = sample_clean.copy()
    for column in ["date_added", "year_added", "month_added", "release_lag_years"]:
        undated[column] = pd.NA
    monkeypatch.setattr(dashboard_data, "load_demo_data", lambda: undated)

    app = run_app()

    assert not app.exception
    assert any("date added" in info.value for info in app.info)


def test_app_explains_what_to_do_when_there_is_no_dataset(run_app):
    app = run_app()
    app.toggle(key="use_demo").set_value(False).run()

    assert not app.exception
    assert any("No dataset found" in info.value for info in app.info)


def test_countries_metric_counts_real_countries_only(run_app):
    expected = distinct_countries(load_demo_data())
    app = run_app()

    assert expected == 20  # the generator uses 20 countries; 'Unknown' must not be the 21st
    assert dict((m.label, m.value) for m in app.metric)["Countries"] == str(expected)


def test_app_notes_how_many_movies_fall_outside_the_runtime_chart(run_app, sample_clean, monkeypatch):
    with_outliers = sample_clean.copy()
    movie_rows = with_outliers.index[with_outliers["type"] == "Movie"][:2]
    with_outliers.loc[movie_rows, "duration_minutes"] = [3.0, 312.0]
    monkeypatch.setattr(dashboard_data, "load_demo_data", lambda: with_outliers)

    app = run_app()

    assert not app.exception
    assert any("2 movies shorter than 30 or longer than 210" in c.value for c in app.caption)


def test_app_shows_no_runtime_note_when_every_movie_fits(run_app):
    app = run_app()  # generated runtimes all lie between 45 and 200 minutes

    assert not app.exception
    assert not any("not shown" in c.value for c in app.caption)
