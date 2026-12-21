"""
Generate a SYNTHETIC dataset that mimics the structure (and the messiness) of
the Kaggle "Netflix Movies and TV Shows" CSV.

The data is made up - titles, people and descriptions are randomly assembled -
so it is only useful for trying out the pipeline. For real insights, download
the real file from:
    https://www.kaggle.com/datasets/shivamb/netflix-shows

Usage:
    python generate_sample_data.py --rows 2000
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import MONTH_FULL, RANDOM_STATE, SAMPLE_DATA_PATH

logger = logging.getLogger(__name__)

# Vocabulary: genre -> (relative popularity, description keywords)
MOVIE_GENRES = {
    "Dramas": (20, ["family", "struggle", "secret", "love", "redemption", "tragedy", "small town"]),
    "Comedies": (14, ["hilarious", "mishap", "wedding", "friends", "awkward", "road trip"]),
    "Action & Adventure": (10, ["heist", "chase", "mercenary", "explosive", "rescue", "revenge"]),
    "Documentaries": (10, ["investigation", "true story", "interviews", "history", "archive", "activists"]),
    "International Movies": (18, ["culture", "tradition", "village", "migration", "festival", "city life"]),
    "Children & Family Movies": (6, ["adventure", "magical", "puppy", "school", "friendship", "toy"]),
    "Thrillers": (6, ["conspiracy", "kidnapping", "detective", "paranoia", "twist", "hostage"]),
    "Horror Movies": (4, ["haunted", "curse", "demon", "isolated cabin", "survivors", "ritual"]),
    "Romantic Movies": (6, ["romance", "long-distance", "heartbreak", "second chance", "proposal", "summer"]),
    "Independent Movies": (6, ["debut", "quirky", "low-budget", "coming-of-age", "drifter", "roadside"]),
    "Stand-Up Comedy": (4, ["comedian", "live show", "stage", "jokes", "tour", "audience"]),
    "Sci-Fi & Fantasy": (4, ["alien", "time travel", "dystopia", "wizard", "space station", "portal"]),
    "Music & Musicals": (3, ["band", "concert", "songwriter", "stage musical", "orchestra", "festival"]),
    "Anime Features": (2, ["spirit", "samurai", "mecha", "magic academy", "legendary sword", "rival"]),
}

TV_GENRES = {
    "International TV Shows": (20, ["culture", "tradition", "village", "migration", "festival", "city life"]),
    "TV Dramas": (18, ["family", "struggle", "secret", "love", "betrayal", "small town"]),
    "TV Comedies": (12, ["hilarious", "workplace", "friends", "awkward", "roommates", "sitcom"]),
    "Crime TV Shows": (10, ["detective", "cartel", "investigation", "heist", "undercover", "trial"]),
    "Reality TV": (8, ["competition", "contestants", "makeover", "dating", "house", "challenge"]),
    "Kids' TV": (8, ["adventure", "magical", "puppy", "school", "friendship", "toy"]),
    "Docuseries": (7, ["investigation", "true story", "interviews", "history", "archive", "science"]),
    "Romantic TV Shows": (6, ["romance", "long-distance", "heartbreak", "second chance", "wedding", "summer"]),
    "Anime Series": (5, ["spirit", "samurai", "mecha", "magic academy", "legendary sword", "rival"]),
    "British TV Shows": (4, ["london", "countryside", "royal", "pub", "inspector", "boarding school"]),
    "TV Action & Adventure": (4, ["chase", "mercenary", "explosive", "rescue", "revenge", "expedition"]),
    "TV Mysteries": (3, ["whodunit", "missing person", "clues", "small town", "conspiracy", "twist"]),
    "TV Sci-Fi & Fantasy": (3, ["alien", "time travel", "dystopia", "wizard", "space station", "portal"]),
    "Korean TV Shows": (4, ["chaebol", "romance", "school", "revenge", "idol", "family"]),
}

COUNTRIES = {
    "United States": 35, "India": 12, "United Kingdom": 8, "Japan": 5, "South Korea": 5,
    "Canada": 4, "France": 3, "Spain": 3, "Mexico": 3, "Egypt": 2, "Turkey": 2,
    "Germany": 2, "Brazil": 2, "Australia": 2, "Nigeria": 1.5, "Indonesia": 1.5,
    "Philippines": 1, "Argentina": 1, "Italy": 1, "Thailand": 1,
}

MOVIE_RATINGS = {
    "TV-MA": 30, "TV-14": 25, "R": 17, "PG-13": 8, "TV-PG": 7, "PG": 6,
    "TV-Y": 3, "TV-G": 2, "TV-Y7": 1.5, "NR": 1, "G": 0.5,
}
TV_RATINGS = {
    "TV-MA": 40, "TV-14": 32, "TV-PG": 10, "TV-Y7": 7, "TV-Y": 4,
    "TV-G": 3, "TV-Y7-FV": 0.5, "NR": 0.3,
}

FIRST_NAMES = [
    "Ava", "Liam", "Noah", "Emma", "Mia", "Lucas", "Sofia", "Ethan", "Zoe", "Omar",
    "Priya", "Arjun", "Yuki", "Hana", "Min-jun", "Carlos", "Elena", "Mateo", "Amara", "Tariq",
    "Chloe", "Daniel", "Fatima", "George", "Isla", "Jon", "Kavya", "Leo", "Maya", "Nadia",
    "Oscar", "Paula", "Quinn", "Rohan", "Sara", "Tomas", "Uma", "Victor", "Wen", "Zara",
]
LAST_NAMES = [
    "Smith", "Patel", "Kim", "Garcia", "Nguyen", "Khan", "Silva", "Rossi", "Sato", "Ali",
    "Brown", "Martin", "Lopez", "Singh", "Tanaka", "Dubois", "Muller", "Haddad", "Okafor", "Costa",
    "Evans", "Fischer", "Gomez", "Hughes", "Ito", "Jensen", "Kaur", "Lee", "Moreau", "Novak",
    "Ortiz", "Park", "Reyes", "Sharma", "Torres", "Usman", "Varga", "Wong", "Yilmaz", "Zhang",
]

TITLE_ADJECTIVES = [
    "Silent", "Broken", "Golden", "Hidden", "Last", "Midnight", "Crimson", "Lost", "Wild", "Electric",
    "Forgotten", "Burning", "Distant", "Secret", "Rising", "Final", "Velvet", "Hollow", "Bright", "Frozen",
]
TITLE_NOUNS = [
    "Harbor", "Kingdom", "Letters", "Garden", "Signal", "Empire", "Summer", "Highway", "Orchard", "Echo",
    "Witness", "Horizon", "Promise", "Mirror", "Fortune", "Shadow", "River", "Station", "Island", "Trial",
    "Voyage", "Legacy", "Season", "Frontier", "Lantern", "Compass", "Archive", "Carnival", "Paradise", "Rebel",
]

SUBJECTS = [
    "a young lawyer", "two estranged siblings", "a retired detective", "a group of friends",
    "an ambitious chef", "a small-town teacher", "a rookie reporter", "a disgraced athlete",
    "a widowed farmer", "a gifted student", "an undercover agent", "a struggling musician",
]
ADJECTIVES = ["gripping", "heartwarming", "darkly funny", "thrilling", "poignant", "unforgettable", "bold"]
TEMPLATES = [
    "When {kw1} threatens their world, {subject} must confront {kw2} and uncover the truth behind {kw3}.",
    "Amid {kw1} and {kw2}, {subject} embarks on a journey that changes everything about {kw3}.",
    "{subject} navigates {kw1}, {kw2} and unexpected {kw3} in this {adj} tale.",
    "A {adj} story of {kw1}, {kw2} and {kw3} as {subject} fights to start over.",
]

YEARS_ADDED = list(range(2008, 2022))
YEAR_ADDED_WEIGHTS = [1, 1, 1, 1, 2, 3, 6, 20, 70, 150, 250, 350, 300, 180]


# Helpers
def _normalise(weights) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    return w / w.sum()


def _weighted_pick(rng: np.random.Generator, mapping: dict) -> str:
    keys = list(mapping)
    return str(rng.choice(keys, p=_normalise(list(mapping.values()))))


def _build_name_pool(
    rng: np.random.Generator, size: int, exponent: float
) -> tuple[list[str], np.ndarray]:
    """Create `size` unique names with a Zipf-like popularity distribution."""
    names: set[str] = set()
    while len(names) < size:
        names.add(f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}")
    pool = sorted(names)
    rng.shuffle(pool)
    weights = _normalise(1 / np.arange(1, size + 1) ** exponent)
    return pool, weights


def _pick_people(rng, pool, weights, low: int, high: int) -> str:
    k = int(rng.integers(low, high + 1))
    return ", ".join(rng.choice(pool, size=k, replace=False, p=weights))


def _pick_genres(rng, genre_map: dict) -> list[str]:
    names = list(genre_map)
    probs = _normalise([genre_map[g][0] for g in names])
    k = int(rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20]))
    return [str(g) for g in rng.choice(names, size=k, replace=False, p=probs)]


def _make_description(rng, genres: list[str], genre_map: dict) -> str:
    keyword_pool = [kw for g in genres for kw in genre_map[g][1]]
    kws = rng.choice(keyword_pool, size=3, replace=len(keyword_pool) < 3)
    text = str(rng.choice(TEMPLATES)).format(
        subject=rng.choice(SUBJECTS), adj=rng.choice(ADJECTIVES),
        kw1=kws[0], kw2=kws[1], kw3=kws[2],
    )
    return text[0].upper() + text[1:]


def _make_title(rng, used: set[str]) -> str:
    patterns = [
        lambda: f"The {rng.choice(TITLE_ADJECTIVES)} {rng.choice(TITLE_NOUNS)}",
        lambda: f"{rng.choice(TITLE_NOUNS)} of {rng.choice(TITLE_NOUNS)}s",
        lambda: f"{rng.choice(TITLE_ADJECTIVES)} {rng.choice(TITLE_NOUNS)}",
    ]
    title = patterns[int(rng.integers(0, len(patterns)))]()
    while title in used:  # keep titles unique
        title = f"{title} {int(rng.integers(2, 9))}"
    used.add(title)
    return title


def _make_country(rng) -> str:
    countries = [_weighted_pick(rng, COUNTRIES)]
    if rng.random() < 0.15:
        extra = _weighted_pick(rng, COUNTRIES)
        if extra not in countries:
            countries.append(extra)
    return ", ".join(countries)


def _make_date_added(rng) -> tuple[int, str]:
    year = int(rng.choice(YEARS_ADDED, p=_normalise(YEAR_ADDED_WEIGHTS)))
    month = MONTH_FULL[int(rng.integers(0, 12))]
    day = int(rng.integers(1, 29))
    text = f"{month} {day}, {year}"
    if rng.random() < 0.2:  # the real dataset has stray leading spaces
        text = " " + text
    return year, text


# Main generator
def generate_sample_data(
    n_rows: int = 2000,
    seed: int = RANDOM_STATE,
    path: str | Path = SAMPLE_DATA_PATH,
) -> pd.DataFrame:
    """Create the synthetic dataset, write it to `path` and return it."""
    rng = np.random.default_rng(seed)
    actors, actor_w = _build_name_pool(rng, 1000, exponent=0.3)
    directors, director_w = _build_name_pool(rng, 300, exponent=0.4)

    used_titles: set[str] = set()
    records = []

    for _ in range(n_rows):
        is_movie = rng.random() < 0.69
        genre_map = MOVIE_GENRES if is_movie else TV_GENRES
        genres = _pick_genres(rng, genre_map)

        year_added, date_text = _make_date_added(rng)
        lag = int(rng.integers(0, 3)) if rng.random() < 0.55 else int(rng.exponential(9))
        release_year = max(1950, year_added - lag)

        if is_movie:
            duration = f"{int(np.clip(rng.normal(100, 25), 45, 200))} min"
            rating = _weighted_pick(rng, MOVIE_RATINGS)
        else:
            seasons = int(rng.choice(range(1, 11), p=_normalise([68, 14, 7, 4, 3, 1.5, 1, 0.8, 0.4, 0.3])))
            duration = f"{seasons} Season" + ("s" if seasons > 1 else "")
            rating = _weighted_pick(rng, TV_RATINGS)

        records.append({
            "type": "Movie" if is_movie else "TV Show",
            "title": _make_title(rng, used_titles),
            "director": (
                _pick_people(rng, directors, director_w, 1, 2)
                if rng.random() > (0.06 if is_movie else 0.60) else np.nan
            ),
            "cast": _pick_people(rng, actors, actor_w, 3, 8) if rng.random() > 0.09 else np.nan,
            "country": _make_country(rng) if rng.random() > 0.09 else np.nan,
            "date_added": date_text if rng.random() > 0.005 else np.nan,
            "release_year": release_year,
            "rating": rating if rng.random() > 0.001 else np.nan,
            "duration": duration,
            "listed_in": ", ".join(genres),
            "description": _make_description(rng, genres, genre_map),
        })

    df = pd.DataFrame(records)
    df.insert(0, "show_id", [f"s{i}" for i in range(1, len(df) + 1)])

    # --- Reproduce a few real-world data-quality problems ------------------ #
    movie_idx = df.index[df["type"] == "Movie"]
    for i in rng.choice(movie_idx, size=3, replace=False):
        df.loc[i, ["rating", "duration"]] = [df.loc[i, "duration"], np.nan]  # runtime in rating

    duplicates = df.sample(5, random_state=seed)
    df = pd.concat([df, duplicates], ignore_index=True)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Generated %s synthetic rows -> %s", len(df), path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Generate synthetic Netflix-style data")
    parser.add_argument("--rows", type=int, default=2000, help="number of titles to generate")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--output", type=Path, default=SAMPLE_DATA_PATH)
    args = parser.parse_args()
    generate_sample_data(args.rows, args.seed, args.output)