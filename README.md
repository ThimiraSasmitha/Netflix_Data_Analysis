# Netflix Data Analysis
[![Tests](https://github.com/ThimiraSasmitha/Netflix_Data_Analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/ThimiraSasmitha/Netflix_Data_Analysis/actions/workflows/tests.yml)

An end-to-end data analysis project on the **Netflix Movies & TV Shows** dataset, built with Python and pandas. It cleans the raw data, explores how the catalog has grown and what it contains, exports the results as tables and charts, and includes a content-based recommender that suggests similar titles.

Everything runs from one command: `python main.py`.

## Features

- **Data cleaning** that handles the real quirks of the dataset: stray whitespace, missing values, duplicate titles, runtimes stored in the `rating` column, and inconsistent date formats.
- **15+ analyses**: growth over time, seasonality by month, top countries, genres, directors and actors, maturity ratings, movie runtimes, TV season counts, how long titles wait before reaching Netflix, and which genres appear together.
- **15 charts** (matplotlib + seaborn) and **19 CSV tables**, saved to `outputs/`.
- **Plain-English insights** generated from the results and written to `outputs/insights.txt`.
- **Content-based recommender** (TF-IDF + cosine similarity) that finds titles similar to one you name, with fuzzy title matching.
- **Synthetic data generator**, so the whole pipeline can be tried without downloading anything.
- **Test suite** (53 tests with pytest).

## Gallery

| | |
|---|---|
| ![Titles added per year](images/04_additions_per_year.png) | ![Top countries](images/09_top_countries.png) |
| ![Top genres](images/10_top_genres.png) | ![Additions by year and month](images/05_monthly_heatmap.png) |

## Key findings

Results from running the pipeline on the full dataset (8,806 titles after cleaning):

- **Movies outnumber TV shows more than two to one**: 69.6% of titles are movies and 30.4% are TV shows.
- **2019 was the peak year for additions**, with 2,015 titles added to the catalog.
- **July is the busiest month for new content** (827 titles across all years) and February the quietest (563).
- **The United States leads production**: 3,690 titles (41.9% of the catalog) list the US as a country. Co-productions count toward every country they list, so country shares add up to more than 100%.
- **The most common genres** are International Movies, Dramas and Comedies.
- **Adult-oriented content dominates**: 45.5% of titles are rated TV-MA, R or NC-17.
- **Movies are short**: the median runtime is 98 minutes, and 18.6% run longer than two hours.
- **Most TV shows get one season**: 67.0% have a single season.
- **Content arrives quickly**: titles typically reach Netflix about a year after release, and 63.1% are added within two years.
- **Most frequent director:** Rajiv Chilaka (22 titles). **Most frequent cast member:** Anupam Kher (43 titles).

*The dataset is a snapshot that ends in 2021, so the most recent year is incomplete.*

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/<ThimiraSasmitha>/Netflix_Data_Analysis.git
cd Netflix_Data_Analysis

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

Requires Python 3.10 or newer.

### 2. Get the data

Download `netflix_titles.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/shivamb/netflix-shows) and place it in `data/raw/`:

```
data/raw/netflix_titles.csv
```

Or use the Kaggle CLI (this needs a [Kaggle API token](https://www.kaggle.com/docs/api)). Create the folder first, because the CLI does not:

```bash
mkdir -p data/raw
kaggle datasets download -d shivamb/netflix-shows --unzip -p data/raw
```

No Kaggle account? Skip this step and use `--sample` below to run on synthetic data.

### 3. Run the pipeline

```bash
python main.py
```

Results appear in the `outputs/` folder.

## Usage

| Command | What it does |
|---|---|
| `python main.py` | Runs the full pipeline on `data/raw/netflix_titles.csv` |
| `python main.py --data path/to/file.csv` | Uses a CSV stored somewhere else |
| `python main.py --sample` | Generates and analyzes **synthetic** demo data |
| `python main.py --sample --sample-size 5000` | Same, with a custom number of rows |
| `python main.py --skip-plots` | Produces the tables and insights only |
| `python main.py --recommend "Stranger Things"` | Also prints similar titles |
| `python main.py --recommend "Stranger Things" --top 5` | Limits the recommendations to 5 |

`--sample` data is randomly generated, and its results say nothing about the real Netflix catalog. It also overwrites the contents of `outputs/`, so run `python main.py` again to restore the real results.

## Output

```
outputs/
├── figures/        15 PNG charts
├── tables/         19 CSV result tables (top countries, genre trends, ...)
└── insights.txt    key findings in plain English
data/processed/
└── netflix_clean.csv    the cleaned dataset
```

## How it works

```
data/raw/netflix_titles.csv
        │
        ▼
 data_loader.py        load the CSV and validate its columns
        │
        ▼
 data_cleaning.py      clean, parse dates and durations, add features
        │
        ▼
 analysis.py           compute result tables and written insights
        │
        ├──▶ visualizations.py     render the charts
        └──▶ recommender.py        TF-IDF similarity search
```

**Cleaning steps:** trim whitespace; move runtimes that landed in the `rating` column back to `duration`; drop rows without a title or type and remove duplicates; parse `date_added` and derive year, month and weekday; split `duration` into `duration_minutes` (movies) and `num_seasons` (TV shows); fill missing director, cast, country and rating with `Unknown`; group ratings into Kids, Older Kids, Teens, Adults and Unrated.

**Recommender:** each title becomes a weighted text document built from its genres (weighted most heavily), director, cast, country and plot description. TF-IDF turns that into a vector, and cosine similarity finds the closest titles. Titles can be typed in any case, and close misspellings still match.

## Project structure

```
Netflix_Data_Analysis/
├── main.py                   command-line entry point
├── config.py                 paths, constants and plot styling
├── data_loader.py            load and save datasets
├── data_cleaning.py          cleaning and feature engineering
├── analysis.py               analyses and insight generation
├── visualizations.py         charts
├── recommender.py            content-based recommender
├── generate_sample_data.py   synthetic demo data
├── tests/                    pytest test suite
├── images/                   charts shown in this README
├── requirements.txt
└── requirements-dev.txt      adds pytest
```

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover loading, cleaning, every analysis table, the recommender and an end-to-end run that renders all 15 charts. They use a small hand-built dataset with known answers, plus the synthetic generator, so they need no downloads and finish in a few seconds.

## Data source

The data comes from the [Netflix Movies and TV Shows](https://www.kaggle.com/datasets/shivamb/netflix-shows) dataset on Kaggle (CC0 license). It is a snapshot of the catalog that runs up to 2021, so it does not reflect Netflix's current library.

This project is not affiliated with or endorsed by Netflix.

## License

See the [LICENSE](LICENSE) file.