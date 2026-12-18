# MUSICIQ — AI-Powered Music Intelligence & Recommendation Platform

A complete **BCA 5th Semester** academic project and GitHub portfolio application built with **Python, Streamlit, Scikit-learn, Librosa, Plotly, SQLAlchemy, and MySQL (with automatic SQLite local fallback)**.

## Modules Included
1. **Music Analytics Dashboard:** Total songs analysed, unique artists, play counts, genre distribution, monthly/yearly insights, and top tracks.
2. **Intelligent Song Analyzer:** Upload MP3/WAV files to extract BPM, tempo, energy, loudness, spectral features, and 13 MFCC coefficients with Librosa.
3. **AI Song Recommendation:** Cosine Similarity / KNN track similarity and preference-based recommendations with plain-English explanations.
4. **Music Mood Detection:** Random Forest classifier predicting `Happy`, `Sad`, `Energetic`, or `Relaxing` with confidence scores.
5. **Music Genre Classification:** Random Forest classifier with live accuracy metrics and confusion matrix evaluation.
6. **Smart Playlist Generator:** Generates `Gym`, `Travel`, `Study`, and `Relaxation` playlists with database saving.
7. **Spotify Integration (Optional):** OAuth 2.0 & API client with graceful offline fallback when credentials are absent.

## Quick Setup (Windows 10/11 — Python 3.13)
```powershell
cd MUSICIQ
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python data\generate_sample_data.py
python ml\train_models.py
streamlit run app.py
```

## Using MySQL Instead of SQLite
1. Create the database using `database/schema.sql`.
2. Update `.env`:
   - `USE_SQLITE_FALLBACK=false`
   - `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_NAME`

## Running Automated Tests
```powershell
pytest -v
```

## Obtaining Larger Datasets
The ZIP includes a lightweight 150-song sample (`data/sample_songs.csv`). To scale up, download a public Spotify tracks CSV dataset from Kaggle, map its audio feature columns (`tempo`, `energy`, `danceability`, `valence`, `loudness`, `acousticness`), and re-run `python ml\train_models.py`.
