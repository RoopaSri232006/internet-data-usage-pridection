# Internet Data Usage — Streamlit App

This repository contains a small Streamlit app that trains a quick regression model from a CSV dataset (`internet_users.csv` by default).

How to run locally

1. Create and activate a virtual environment (Windows PowerShell example):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

2. The app will open at `http://localhost:8501`.

Deploy to Streamlit Community Cloud

1. Push this repo to GitHub.
2. On https://share.streamlit.io, click **New app** and connect your GitHub repository.
3. Select the repository and branch, set `app.py` as the main file, and deploy.

Notes

- The app will auto-convert columns to numeric where possible, drop fully-missing feature columns, impute missing values, and scale features before training.
- You can download the trained model (`.joblib`) from the web UI after training.
