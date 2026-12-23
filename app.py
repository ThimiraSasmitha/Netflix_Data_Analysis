"""
Netflix Data Explorer - an interactive Streamlit dashboard.

Run it from the project folder:

    streamlit run app.py

It reads the data produced by `python main.py` (data/processed/netflix_clean.csv),
or cleans data/raw/netflix_titles.csv on the fly. With neither present it falls
back to synthetic demo data.
"""