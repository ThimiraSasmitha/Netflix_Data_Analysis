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

