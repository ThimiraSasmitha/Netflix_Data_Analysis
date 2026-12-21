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
    "United States": 35, "India": 12, "United Kingdom": 8, "Japan": 5, "South Korea": 5, "Canada": 4,
    "France": 3, "Spain": 3, "Mexico": 3, "Egypt": 2, "Turkey": 2,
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
