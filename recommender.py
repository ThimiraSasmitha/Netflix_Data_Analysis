"""
Content-based recommender.

Idea: describe every title as a "bag of words" built from its genres,
director, cast, country and plot description, weigh the words with TF-IDF and
then recommend the titles whose vectors are most similar (cosine similarity)
to the one the user likes.
"""

from __future__ import annotations

import difflib
import logging

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from config import UNKNOWN

logger = logging.getLogger(__name__)

RESULT_COLUMNS = ["title", "type", "release_year", "listed_in", "rating"]


def _to_tokens(series: pd.Series) -> pd.Series:
    """
    'Tom Hanks, Meg Ryan' -> 'tomhanks megryan'

    Gluing first and last names together keeps each person/genre a single
    token, so 'Tom Hanks' does not match every other 'Tom'.
    """
    cleaned = series.astype("string").fillna("").replace(UNKNOWN, "")
    cleaned = cleaned.str.lower().str.replace(r"[^a-z0-9,]", "", regex=True)
    return cleaned.str.replace(",", " ", regex=False)

class ContentRecommender:
    """TF-IDF + cosine-similarity recommender over the cleaned catalog."""

    def __init__(self, df: pd.DataFrame, max_features: int = 30000) -> None:
        self.df = df.reset_index(drop=True)
        self.max_features = max_features
        self._titles_lower = self.df["title"].str.lower()
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None

    # ------------------------------------------------------------------ #
    def _build_soup(self) -> pd.Series:
        """Combine the descriptive columns into one weighted text field."""
        genres = _to_tokens(self.df["listed_in"])
        director = _to_tokens(self.df["director"])
        cast = _to_tokens(self.df["cast"])
        country = _to_tokens(self.df["country"])
        description = self.df["description"].astype("string").fillna("")

        # Repeating a field increases its weight in the TF-IDF vector.
        return (
            genres + " " + genres + " " + genres + " "
            + director + " " + director + " "
            + cast + " "
            + country + " "
            + description
        )

    def fit(self) -> "ContentRecommender":
        """Vectorise the catalog. Must be called once before `recommend`."""
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=self.max_features,
            ngram_range=(1, 2),
            min_df=2,
        )
        self.matrix = self.vectorizer.fit_transform(self._build_soup())
        logger.info("Recommender fitted: %s titles x %s features", *self.matrix.shape)
        return self

    # ------------------------------------------------------------------ #
    def _find_index(self, title: str) -> int:
        """Locate a title (case-insensitive, with fuzzy fallback)."""
        query = title.strip().lower()
        exact = np.flatnonzero((self._titles_lower == query).to_numpy())
        if exact.size:
            return int(exact[0])

        close = difflib.get_close_matches(query, self._titles_lower.tolist(), n=1, cutoff=0.6)
        if close:
            match = int(np.flatnonzero((self._titles_lower == close[0]).to_numpy())[0])
            logger.info("'%s' not found - using closest match '%s'", title, self.df.loc[match, "title"])
            return match

        suggestions = self.df["title"].sample(min(5, len(self.df)), random_state=0).tolist()
        raise ValueError(f"Title '{title}' not found. Examples of valid titles: {suggestions}")

    def recommend(self, title: str, n: int = 10, same_type: bool = False) -> pd.DataFrame:
        """
        Return the n titles most similar to `title`.

        Parameters
        ----------
        same_type : if True only recommend the same kind of content
                    (movies for a movie, TV shows for a TV show).
        """
        if self.matrix is None:
            raise RuntimeError("Call fit() before recommend().")

        idx = self._find_index(title)
        scores = linear_kernel(self.matrix[idx], self.matrix).ravel()
        scores[idx] = -1.0  # never recommend the title itself

        if same_type:
            other_type = (self.df["type"] != self.df.loc[idx, "type"]).to_numpy()
            scores[other_type] = -1.0

        top = np.argsort(scores)[::-1][:n]
        result = self.df.loc[top, RESULT_COLUMNS].copy()
        result["similarity"] = scores[top].round(3)
        return result.reset_index(drop=True)