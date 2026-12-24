# Student Performance Intelligence System
## Run on Windows
    py -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py
Then: Data Management → upload `mat2.csv` → Run Analysis.

`core.py` holds the notebook logic; `app.py` is the interface.
Training also writes `models.joblib`. Uploading a different dataset clears old results.
