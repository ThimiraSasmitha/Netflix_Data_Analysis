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

from _future__ import annotations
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
