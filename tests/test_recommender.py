import pytest

from recommender import RESULT_COLUMNS, ContentRecommender


@pytest.fixture(scope="module")
def recommender(sample_clean):
    return ContentRecommender(sample_clean).fit()


@pytest.fixture(scope="module")
def query_title(sample_clean):
    return sample_clean["title"].iloc[0]


def test_recommend_before_fit_raises(sample_clean):
    with pytest.raises(RuntimeError, match="fit"):
        ContentRecommender(sample_clean).recommend("anything")


def test_returns_requested_number_of_results_with_expected_columns(recommender, query_title):
    recs = recommender.recommend(query_title, n=7)

    assert len(recs) == 7
    assert list(recs.columns) == RESULT_COLUMNS + ["similarity"]


def test_never_recommends_the_query_title(recommender, query_title):
    recs = recommender.recommend(query_title, n=25)
    assert query_title not in set(recs["title"])


def test_results_are_sorted_by_similarity_within_valid_range(recommender, query_title):
    similarity = recommender.recommend(query_title, n=15)["similarity"]

    assert similarity.is_monotonic_decreasing
    assert similarity.between(0, 1).all()


def test_title_lookup_is_case_insensitive(recommender, query_title):
    original = recommender.recommend(query_title, n=5)
    shouted = recommender.recommend(query_title.upper(), n=5)
    assert list(original["title"]) == list(shouted["title"])


def test_same_type_filter_only_returns_matching_content_type(recommender, sample_clean):
    tv_title = sample_clean.loc[sample_clean["type"] == "TV Show", "title"].iloc[0]
    recs = recommender.recommend(tv_title, n=10, same_type=True)
    assert (recs["type"] == "TV Show").all()


def test_close_misspelling_still_finds_a_match(recommender, query_title):
    typo = query_title[:-1] if len(query_title) > 6 else query_title
    recs = recommender.recommend(typo, n=3)
    assert len(recs) == 3


def test_unknown_title_raises_with_suggestions(recommender):
    with pytest.raises(ValueError, match="not found"):
        recommender.recommend("zzqx wvvk jjpq 99999")


def test_recommendations_share_genres_with_the_query(recommender, sample_clean, query_title):
    """Genres carry the most weight, so most top picks should overlap in genre."""
    query_genres = set(
        sample_clean.loc[sample_clean["title"] == query_title, "listed_in"].iloc[0].split(", ")
    )
    recs = recommender.recommend(query_title, n=5)
    overlaps = [
        bool(query_genres & set(genres.split(", "))) for genres in recs["listed_in"]
    ]
    assert sum(overlaps) >= 4