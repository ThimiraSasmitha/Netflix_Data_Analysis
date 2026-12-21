import pandas as pd

from analysis import (
    country_content_mix,
    dataset_overview,
    explode_multivalue,
    generate_insights,
    genre_cooccurrence,
    monthly_addition_matrix,
    rating_group_distribution,
    release_decade_distribution,
    run_all_analyses,
    save_tables,
    titles_added_per_year,
    top_values,
    type_distribution,
)
from config import MONTH_ABBR, RATING_GROUP_ORDER

# After cleaning, the fixture from conftest.py holds five titles:
#
#   Alpha    Movie    2021-09  US + India   Dramas, Comedies          cast: A, B   dir: One
#   Beta     TV Show  2019-01  Japan        Anime Series, Intl TV     cast: A
#   Gamma    Movie    2020-03  (unknown)    Documentaries             dir: One
#   Delta    Movie    (none)   Canada       Dramas                    cast: C      dir: Two
#   Epsilon  TV Show  2017-06  UK           Kids' TV                  cast: A, C


# explode_multivalue
def test_explode_creates_one_row_per_value(clean_df):
    alpha = explode_multivalue(clean_df[clean_df["title"] == "Alpha"], "listed_in")
    assert sorted(alpha["listed_in"]) == ["Comedies", "Dramas"]


def test_explode_drops_unknown_and_empty_values(clean_df):
    countries = explode_multivalue(clean_df, "country")["country"]
    assert "Unknown" not in set(countries)
    assert "" not in set(countries)
    assert countries.notna().all()


def test_explode_returns_a_unique_index(clean_df):
    # Regression test: duplicate index labels used to break pd.crosstab alignment
    exploded = explode_multivalue(clean_df, "listed_in")
    assert exploded.index.is_unique


# Catalog overview
def test_dataset_overview_counts(clean_df):
    overview = dataset_overview(clean_df).set_index("metric")["value"]
    assert overview["Total titles"] == 5
    assert overview["Movies"] == 3
    assert overview["TV Shows"] == 2
    assert overview["Unique directors"] == 2
    assert overview["Unique actors"] == 3
    assert overview["First year added"] == 2017
    assert overview["Last year added"] == 2021


def test_type_distribution(clean_df):
    dist = type_distribution(clean_df).set_index("type")
    assert dist.loc["Movie", "count"] == 3
    assert dist.loc["TV Show", "count"] == 2
    assert dist.loc["Movie", "percentage"] == 60.0
    assert dist["percentage"].sum() == 100.0


# Time-based tables
def test_titles_added_per_year_has_no_gaps_and_correct_totals(clean_df):
    yearly = titles_added_per_year(clean_df)

    assert list(yearly.index) == [2017, 2018, 2019, 2020, 2021]  # 2018 is filled with zeros
    assert yearly.loc[2018, "Total"] == 0
    assert yearly["Total"].sum() == 4  # Delta has no date, so it is excluded
    assert yearly.loc[2017, "TV Show"] == 1
    assert yearly.loc[2021, "Movie"] == 1
    assert (yearly["Movie"] + yearly["TV Show"] == yearly["Total"]).all()


def test_monthly_matrix_has_twelve_month_columns(clean_df):
    matrix = monthly_addition_matrix(clean_df)
    assert list(matrix.columns) == MONTH_ABBR
    assert matrix.to_numpy().sum() == 4
    assert matrix.loc[2021, "Sep"] == 1


def test_release_decades(clean_df):
    decades = release_decade_distribution(clean_df)
    assert decades.loc[2020].sum() == 1  # Alpha (2020)
    assert decades.loc[2010].sum() == 4  # Beta, Gamma, Delta, Epsilon


# Top-N tables
def test_top_values_ranks_by_frequency(clean_df):
    actors = top_values(clean_df, "cast")
    assert actors.iloc[0]["cast"] == "Actor A"
    assert actors.iloc[0]["count"] == 3
    assert list(actors.columns) == ["cast", "count"]


def test_top_values_can_filter_by_content_type(clean_df):
    tv_actors = top_values(clean_df, "cast", content_type="TV Show").set_index("cast")["count"]
    assert tv_actors["Actor A"] == 2
    assert tv_actors["Actor C"] == 1
    assert "Actor B" not in tv_actors.index  # only appears in a movie


def test_top_values_excludes_unknown(clean_df):
    countries = top_values(clean_df, "country")
    assert "Unknown" not in set(countries["country"])
    assert set(countries["country"]) == {"United States", "India", "Japan", "Canada", "United Kingdom"}


def test_top_values_respects_n(clean_df):
    assert len(top_values(clean_df, "cast", n=2)) == 2


def test_country_mix_splits_by_type(clean_df):
    mix = country_content_mix(clean_df)
    assert mix.loc["Japan", "TV Show"] == 1
    assert mix.loc["Japan", "Movie"] == 0
    assert mix.loc["Canada", "Movie"] == 1


# Ratings and genres
def test_rating_groups_follow_the_configured_order(clean_df):
    groups = rating_group_distribution(clean_df)
    assert list(groups.index) == RATING_GROUP_ORDER
    assert groups.loc["Adults", "Movie"] == 2   # Alpha, Delta
    assert groups.loc["Teens", "TV Show"] == 1  # Beta
    assert groups.loc["Kids", "TV Show"] == 1   # Epsilon
    assert groups.loc["Unrated", "Movie"] == 1  # Gamma


def test_genre_cooccurrence_is_symmetric_with_genre_totals_on_the_diagonal(clean_df):
    matrix = genre_cooccurrence(clean_df, content_type="Movie")

    assert (matrix == matrix.T).all().all()
    assert matrix.loc["Dramas", "Dramas"] == 2        # Alpha + Delta
    assert matrix.loc["Comedies", "Comedies"] == 1
    assert matrix.loc["Dramas", "Comedies"] == 1      # only Alpha has both
    assert matrix.loc["Dramas", "Documentaries"] == 0


# Orchestration and insights
def test_run_all_analyses_returns_non_empty_tables(clean_df):
    tables = run_all_analyses(clean_df)
    assert len(tables) >= 15
    for name, table in tables.items():
        assert isinstance(table, pd.DataFrame), name
        assert not table.empty, f"table '{name}' is empty"


def test_generate_insights_returns_readable_sentences(clean_df):
    insights = generate_insights(clean_df, run_all_analyses(clean_df))

    assert len(insights) >= 8
    assert all(isinstance(line, str) and line.strip() for line in insights)
    assert "5 titles" in insights[0]
    assert "60.0% movies" in insights[0]


def test_save_tables_writes_one_csv_per_table(clean_df, tmp_path):
    tables = run_all_analyses(clean_df)
    save_tables(tables, tmp_path)

    written = sorted(p.stem for p in tmp_path.glob("*.csv"))
    assert written == sorted(tables)