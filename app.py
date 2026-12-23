"""
Netflix Data Explorer - an interactive Streamlit dashboard.

Run it from the project folder:

    streamlit run app.py

It reads the data produced by `python main.py` (data/processed/netflix_clean.csv),
or cleans data/raw/netflix_titles.csv on the fly. With neither present it falls
back to synthetic demo data.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import dashboard_charts as charts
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
from recommender import ContentRecommender

st.set_page_config(page_title="Netflix Data Explorer", page_icon="🎬", layout="wide")

TABLE_COLUMNS = [
    "title", "type", "release_year", "country", "listed_in", "rating", "duration", "director",
]


# Cached loaders
@st.cache_data(show_spinner="Loading data...")
def load_data(use_demo: bool) -> pd.DataFrame:
    return load_demo_data() if use_demo else load_real_data()


@st.cache_resource(show_spinner="Building the recommender (first time only)...")
def get_recommender(_df: pd.DataFrame, data_key: str) -> ContentRecommender:
    return ContentRecommender(_df).fit()


# Header and data source
st.title("🎬 Netflix Data Explorer")
st.caption("Explore the Netflix catalog: filter it, chart it, search it and find similar titles.")

real_available = real_data_available()
use_demo = st.sidebar.toggle(
    "Use synthetic demo data",
    value=not real_available,
    key="use_demo",
    help="Randomly generated titles for trying the app without the Kaggle dataset.",
)

if not real_available and not use_demo:
    st.info(
        "No dataset found. Download `netflix_titles.csv` from Kaggle into `data/raw/` "
        "and run `python main.py`, or switch on **Use synthetic demo data** in the sidebar."
    )
    st.stop()

if use_demo:
    st.warning("You are viewing **synthetic demo data**. These results say nothing about the real Netflix catalog.")

df = load_data(use_demo)
options = filter_options(df)

# Sidebar filters
with st.sidebar:
    st.header("Filters")
    st.caption("Leave a filter empty to include everything.")

    types = st.multiselect("Type", options["types"], key="types")

    if options["year_min"] < options["year_max"]:
        release_years = st.slider(
            "Release year",
            options["year_min"],
            options["year_max"],
            (options["year_min"], options["year_max"]),
            key="release_years",
        )
    else:
        release_years = None

    rating_groups = st.multiselect("Audience", options["rating_groups"], key="rating_groups")
    countries = st.multiselect("Country", options["countries"], key="countries")
    genres = st.multiselect("Genre", options["genres"], key="genres")

filtered = apply_filters(df, types, release_years, rating_groups, countries, genres)
st.markdown(f"**{len(filtered):,}** of {len(df):,} titles match the filters")

if filtered.empty:
    st.warning("No titles match these filters. Try removing one.")
    st.stop()

has_dates = filtered["year_added"].notna().any()

# Tabs
tab_overview, tab_where, tab_people, tab_explore, tab_recommend = st.tabs(
    ["📊 Overview", "🌍 Countries & genres", "👥 People", "🔎 Explore titles", "🎯 Recommender"]
)

# Overview
with tab_overview:
    n_movies = int((filtered["type"] == "Movie").sum())
    n_shows = int((filtered["type"] == "TV Show").sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Titles", f"{len(filtered):,}")
    k2.metric("Movies", f"{n_movies:,}")
    k3.metric("TV shows", f"{n_shows:,}")
    k4.metric("Countries", f"{distinct_countries(filtered):,}")
    movie_minutes = filtered.loc[filtered["type"] == "Movie", "duration_minutes"].dropna()
    k5.metric(
        "Median movie runtime",
        f"{movie_minutes.median():.0f} min" if not movie_minutes.empty else "n/a",
    )

    st.subheader("Titles added per year")
    if has_dates:
        st.altair_chart(charts.additions_chart(titles_added_per_year(filtered)))
    else:
        st.info("None of the selected titles has a date added.")

    left, right = st.columns(2)
    with left:
        st.subheader("Movies vs TV shows")
        st.altair_chart(charts.type_donut(type_distribution(filtered)))
    with right:
        st.subheader("Who is it made for?")
        st.altair_chart(charts.rating_groups_chart(rating_group_distribution(filtered)))

    left, right = st.columns(2)
    with left:
        st.subheader("Release decades")
        st.altair_chart(charts.release_decades_chart(release_decade_distribution(filtered)))
    with right:
        if n_movies and n_shows:
            kind = st.radio("Durations of", ["Movies", "TV shows"], horizontal=True, key="duration_kind")
        else:
            kind = "Movies" if n_movies else "TV shows"
        if kind == "Movies":
            st.subheader("Movie runtimes")
            if movie_minutes.empty:
                st.info("No runtime information for these movies.")
            else:
                st.altair_chart(charts.movie_runtime_chart(filtered))
                outside = charts.movies_outside_runtime_range(filtered)
                if outside:
                    low, high = charts.RUNTIME_RANGE
                    st.caption(
                        f"{outside:,} movie{'s' if outside != 1 else ''} shorter than {low} "
                        f"or longer than {high} minutes not shown."
                    )
        else:
            st.subheader("Seasons per TV show")
            st.altair_chart(charts.tv_seasons_chart(filtered))

# Countries & genres
with tab_where:
    top_n = st.slider("How many to show", 5, 20, 10, key="top_n_where")

    left, right = st.columns(2)
    with left:
        st.subheader("Top countries")
        mix = country_content_mix(filtered, n=top_n) if filtered["country"].ne("Unknown").any() else None
        if mix is not None and not mix.empty:
            st.altair_chart(charts.country_mix_chart(mix))
        else:
            st.info("No country information for these titles.")
    with right:
        genre_scope = st.radio("Genres of", ["All", "Movie", "TV Show"], horizontal=True, key="genre_scope")
        st.subheader("Top genres")
        genres_table = top_values(
            filtered, "listed_in", n=top_n, content_type=None if genre_scope == "All" else genre_scope
        )
        if genres_table.empty:
            st.info("No genres for this selection.")
        else:
            st.altair_chart(charts.top_bar_chart(genres_table, "listed_in"))

    st.subheader("Top genres over time")
    if has_dates:
        trend = genre_trend_over_time(filtered, n=5)
        if trend.empty:
            st.info("Not enough data to show a trend.")
        else:
            st.altair_chart(charts.genre_trend_chart(trend))
    else:
        st.info("None of the selected titles has a date added.")

# People
with tab_people:
    c1, c2 = st.columns([1, 2])
    people_scope = c1.radio("Show", ["All", "Movie", "TV Show"], horizontal=True, key="people_scope")
    people_n = c2.slider("How many to show", 5, 20, 10, key="top_n_people")
    scope = None if people_scope == "All" else people_scope

    left, right = st.columns(2)
    with left:
        st.subheader("Most frequent directors")
        directors = top_values(filtered, "director", n=people_n, content_type=scope)
        if directors.empty:
            st.info("No director information for this selection.")
        else:
            st.altair_chart(charts.top_bar_chart(directors, "director", color=charts.NEUTRAL_COLOR))
    with right:
        st.subheader("Most frequent cast members")
        actors = top_values(filtered, "cast", n=people_n, content_type=scope)
        if actors.empty:
            st.info("No cast information for this selection.")
        else:
            st.altair_chart(charts.top_bar_chart(actors, "cast", color=charts.NEUTRAL_COLOR))

# Explore titles
with tab_explore:
    query = st.text_input(
        "Search titles, cast, directors, genres or plot",
        placeholder="e.g. detective, Anupam Kher, anime...",
        key="query",
    )
    results = search_titles(filtered, query)
    st.caption(f"{len(results):,} titles")
    st.dataframe(results[TABLE_COLUMNS], hide_index=True)
    st.download_button(
        "Download these results (CSV)",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="netflix_titles_filtered.csv",
        mime="text/csv",
    )

# Recommender
with tab_recommend:
    st.write(
        "Pick a title and get the most similar ones, based on genres, director, cast, "
        "country and plot description. This searches the **whole** catalog, not just the filtered titles."
    )
    titles = sorted(df["title"].dropna().unique())
    choice = st.selectbox(
        "Title", titles, index=None, placeholder="Start typing a title...", key="rec_title"
    )

    c1, c2 = st.columns([1, 2])
    same_type = c1.checkbox("Same type only", key="rec_same_type")
    n_recs = c2.slider("Recommendations", 3, 20, 10, key="rec_n")

    if choice:
        picked = df[df["title"] == choice].iloc[0]
        year = f"{int(picked['release_year'])}" if pd.notna(picked["release_year"]) else "year unknown"
        st.markdown(f"**{picked['title']}** ({picked['type']}, {year}) - {picked['listed_in']}")
        if picked["description"]:
            st.caption(picked["description"])

        recommender = get_recommender(df, data_key=f"{'demo' if use_demo else 'real'}-{len(df)}")
        recommendations = recommender.recommend(choice, n=n_recs, same_type=same_type)
        st.subheader("You might also like")
        st.dataframe(recommendations, hide_index=True)
