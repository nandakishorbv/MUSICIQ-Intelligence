import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import streamlit as st

import config
from database.db import load_songs_df, save_playlist
from core.audio_analyzer import analyze_audio_bytes
from core.recommender import recommend_similar_songs, recommend_by_preferences
from core.playlist_generator import generate_smart_playlist
from core.spotify_client import SpotifyClient
from ml.evaluate_models import evaluate_all, predict_mood, predict_genre, ensure_artifacts

st.set_page_config(
    page_title="MUSICIQ — AI Music Intelligence",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Animated dark music-analytics theme CSS
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Animated dark background */
    .stApp {
        background: linear-gradient(-45deg, #090909, #121212, #0b1912, #121212);
        background-size: 400% 400%;
        animation: bgShift 18s ease infinite;
        color: #FFFFFF;
    }
    @keyframes bgShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Glassmorphic Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(5, 5, 5, 0.92);
        border-right: 1px solid rgba(29, 185, 84, 0.22);
        backdrop-filter: blur(12px);
    }

    /* Styled Sidebar Menu Buttons (Radio -> Pills) */
    [data-testid="stSidebar"] div[role="radiogroup"] > label {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 10px 14px;
        margin-bottom: 8px;
        cursor: pointer;
        transition: all 0.25s ease;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background: rgba(29, 185, 84, 0.14);
        border-color: rgba(29, 185, 84, 0.6);
        transform: translateX(5px);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] {
        background: linear-gradient(90deg, rgba(29, 185, 84, 0.28), rgba(29, 185, 84, 0.08));
        border-color: #1DB954;
        box-shadow: 0 0 14px rgba(29, 185, 84, 0.25);
    }

    /* Fade-in animation for content */
    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Hero Banner + Equalizer Bars */
    .hero-banner {
        background: linear-gradient(120deg, rgba(29, 185, 84, 0.18), rgba(18, 18, 18, 0.95));
        border: 1px solid rgba(29, 185, 84, 0.35);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        animation: fadeUp 0.55s ease-out;
    }
    .eq-bars {
        display: flex;
        align-items: flex-end;
        gap: 4px;
        height: 30px;
    }
    .eq-bars span {
        width: 5px;
        background: #1DB954;
        border-radius: 3px;
        animation: bounce 1.1s infinite ease-in-out;
    }
    .eq-bars span:nth-child(2) { animation-delay: 0.2s; }
    .eq-bars span:nth-child(3) { animation-delay: 0.4s; }
    .eq-bars span:nth-child(4) { animation-delay: 0.1s; }
    .eq-bars span:nth-child(5) { animation-delay: 0.35s; }
    @keyframes bounce {
        0%, 100% { height: 6px; opacity: 0.6; }
        50% { height: 28px; opacity: 1; }
    }

    /* Glass Metric Cards */
    .metric-card {
        background: rgba(24, 24, 24, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 12px;
        backdrop-filter: blur(8px);
        transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        animation: fadeUp 0.6s ease-out;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: #1DB954;
        box-shadow: 0 8px 24px rgba(29, 185, 84, 0.22);
    }
    .metric-value { font-size: 30px; font-weight: 800; color: #1DB954; }
    .metric-label { font-size: 13px; color: #B3B3B3; letter-spacing: 0.4px; }

    /* Animated Song Recommendation Cards */
    .song-card {
        background: rgba(24, 24, 24, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-left: 4px solid #1DB954;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 12px;
        transition: transform 0.25s ease, box-shadow 0.25s ease, background 0.25s ease;
        animation: fadeUp 0.5s ease-out;
    }
    .song-card:hover {
        transform: translateX(6px);
        background: rgba(34, 34, 34, 0.95);
        box-shadow: 0 6px 20px rgba(29, 185, 84, 0.2);
    }

    /* Primary Button Polish */
    .stButton > button {
        background: linear-gradient(90deg, #1DB954, #1ed760);
        color: #000000;
        font-weight: 700;
        border: none;
        border-radius: 24px;
        padding: 10px 24px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .stButton > button:hover {
        transform: scale(1.03);
        box-shadow: 0 0 18px rgba(29, 185, 84, 0.5);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=120)
def get_songs() -> pd.DataFrame:
    return load_songs_df()


def main():
    ensure_artifacts()
    df = get_songs()

    with st.sidebar:
        st.markdown("## 🎧 MUSICIQ")
        st.caption("AI-Powered Music Intelligence & Recommendation Platform")
        st.divider()
        page = st.radio(
            "Navigate",
            [
                "📊 Music Analytics Dashboard",
                "🎵 Intelligent Song Analyzer",
                "🤖 AI Song Recommendation",
                "😊 Music Mood Detection",
                "🎼 Genre Classification",
                "📝 Smart Playlist Generator",
                "🟢 Spotify Integration",
            ],
        )
        st.divider()
        st.caption(f"Loaded Tracks: **{len(df)}** | Storage: Local DB")

    if df.empty:
        st.error("No songs found in database. Run `python data/generate_sample_data.py` first.")
        return

    st.markdown(
        """
        <div class="hero-banner">
            <div>
                <div style="font-size:26px;font-weight:800;letter-spacing:-0.5px;">
                    🎧 MUSICIQ <span style="color:#1DB954;">AI</span>
                </div>
                <div style="color:#B3B3B3;font-size:13px;">
                    Music Intelligence • Audio Analytics • Smart Recommendations
                </div>
            </div>
            <div class="eq-bars">
                <span></span><span></span><span></span><span></span><span></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- MODULE 1 ----------------
    if page == "📊 Music Analytics Dashboard":
        st.title("Music Analytics Dashboard")
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f'<div class="metric-card"><div class="metric-label">Total Songs Analysed</div><div class="metric-value">{len(df)}</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><div class="metric-label">Unique Artists</div><div class="metric-value">{df["artist"].nunique()}</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><div class="metric-label">Total Plays</div><div class="metric-value">{int(df["play_count"].sum()):,}</div></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="metric-card"><div class="metric-label">Avg Popularity</div><div class="metric-value">{df["popularity"].mean():.1f}</div></div>', unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            genre_counts = df["genre"].value_counts().reset_index()
            genre_counts.columns = ["genre", "count"]
            fig1 = px.pie(genre_counts, names="genre", values="count", title="Genre Distribution", hole=0.45, template="plotly_dark")
            st.plotly_chart(fig1, width="stretch")
        with col_b:
            top_artists = df.groupby("artist", as_index=False)["play_count"].sum().sort_values("play_count", ascending=False).head(10)
            fig2 = px.bar(top_artists, x="play_count", y="artist", orientation="h", title="Top 10 Artists by Plays", template="plotly_dark", color_discrete_sequence=["#1DB954"])
            st.plotly_chart(fig2, width="stretch")

        col_c, col_d = st.columns(2)
        with col_c:
            yearly = df.groupby("release_year", as_index=False)["play_count"].sum()
            fig3 = px.line(yearly, x="release_year", y="play_count", markers=True, title="Yearly Listening Statistics", template="plotly_dark", color_discrete_sequence=["#1DB954"])
            st.plotly_chart(fig3, width="stretch")
        with col_d:
            monthly = df.groupby("release_month", as_index=False)["popularity"].mean()
            fig4 = px.bar(monthly, x="release_month", y="popularity", title="Monthly Average Popularity", template="plotly_dark", color_discrete_sequence=["#1ED760"])
            st.plotly_chart(fig4, width="stretch")

        st.subheader("Most Popular Songs")
        st.dataframe(
            df.sort_values("popularity", ascending=False)[["title", "artist", "genre", "mood", "popularity", "play_count", "tempo"]].head(15),
            width="stretch",
            hide_index=True,
        )

    # ---------------- MODULE 2 ----------------
    elif page == "🎵 Intelligent Song Analyzer":
        st.title("Intelligent Song Analyzer")
        st.write("Upload an **MP3** or **WAV** file to extract BPM, tempo, energy, loudness, MFCC, and spectral features using **Librosa**.")
        uploaded = st.file_uploader("Choose an audio file (max 25 MB)", type=["mp3", "wav"])
        if uploaded is not None:
            st.audio(uploaded)
            if st.button("Analyze Audio", type="primary"):
                with st.spinner("Extracting audio features with Librosa..."):
                    try:
                        features = analyze_audio_bytes(uploaded.getvalue(), uploaded.name)
                        st.session_state["last_audio_features"] = features
                        st.success("Audio analysis completed!")
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")

        if "last_audio_features" in st.session_state:
            f = st.session_state["last_audio_features"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tempo (BPM)", f["tempo"])
            m2.metric("Energy", f["energy"])
            m3.metric("Loudness (dB)", f["loudness"])
            m4.metric("Spectral Centroid", f"{f['spectral_centroid']:.0f} Hz")

            fig = go.Figure(go.Bar(x=[f"MFCC {i+1}" for i in range(len(f["mfcc_13"]))], y=f["mfcc_13"], marker_color="#1DB954"))
            fig.update_layout(title="Extracted 13 MFCC Coefficients", template="plotly_dark", height=320)
            st.plotly_chart(fig, width="stretch")

            mood, mood_probs = predict_mood(f)
            genre, genre_probs = predict_genre(f)
            st.info(f"**Predicted Mood:** {mood} ({mood_probs[mood]}%)  |  **Predicted Genre:** {genre} ({genre_probs[genre]}%)")

    # ---------------- MODULE 3 ----------------
    elif page == "🤖 AI Song Recommendation":
        st.title("AI Song Recommendation")
        tab1, tab2 = st.tabs(["Similar Songs (Cosine Similarity / KNN)", "By Audio Preferences"])

        with tab1:
            options = df.apply(lambda r: f"{r['title']} — {r['artist']} ({r['track_id']})", axis=1).tolist()
            selected = st.selectbox("Select a seed track", options)
            top_n = st.slider("Number of recommendations", 3, 10, 5)
            track_id = selected.split("(")[-1].rstrip(")")
            recs = recommend_similar_songs(df, track_id, top_n=top_n)
            for _, row in recs.iterrows():
                st.markdown(
                    f"""<div class="song-card">
                    <b>{row['title']}</b> — {row['artist']} &nbsp;|&nbsp; <span style="color:#1DB954;">{row['similarity_score']}% match</span><br>
                    <small>{row['genre']} • {row['mood']} • {row['tempo']:.0f} BPM • Energy {row['energy']:.2f}</small><br>
                    <small style="color:#B3B3B3;">{row['explanation']}</small>
                    </div>""",
                    unsafe_allow_html=True,
                )

        with tab2:
            c1, c2 = st.columns(2)
            t_tempo = c1.slider("Preferred Tempo (BPM)", 60, 180, 120)
            t_energy = c2.slider("Preferred Energy", 0.0, 1.0, 0.7)
            t_valence = c1.slider("Preferred Mood Positivity (Valence)", 0.0, 1.0, 0.6)
            t_dance = c2.slider("Preferred Danceability", 0.0, 1.0, 0.7)
            pref_recs = recommend_by_preferences(df, t_tempo, t_energy, t_valence, t_dance, top_n=5)
            st.dataframe(pref_recs[["title", "artist", "genre", "mood", "match_score", "explanation"]], width="stretch", hide_index=True)

    # ---------------- MODULE 4 ----------------
    elif page == "😊 Music Mood Detection":
        st.title("Music Mood Detection")
        st.write("Adjust audio features below to run real-time mood classification.")
        c1, c2, c3 = st.columns(3)
        features = {
            "tempo": c1.number_input("Tempo (BPM)", 50.0, 200.0, 122.0),
            "energy": c2.slider("Energy", 0.0, 1.0, 0.72),
            "danceability": c3.slider("Danceability", 0.0, 1.0, 0.75),
            "valence": c1.slider("Valence (Positivity)", 0.0, 1.0, 0.68),
            "loudness": c2.number_input("Loudness (dB)", -30.0, 0.0, -5.5),
            "acousticness": c3.slider("Acousticness", 0.0, 1.0, 0.18),
            "spectral_centroid": c1.number_input("Spectral Centroid (Hz)", 500.0, 5500.0, 2500.0),
            "zcr": c2.number_input("Zero Crossing Rate", 0.01, 0.35, 0.09, format="%.3f"),
            "mfcc_mean": c3.number_input("MFCC Mean", -350.0, 0.0, -110.0),
        }
        mood, probs = predict_mood(features)
        st.success(f"Detected Mood: **{mood}** (Confidence: **{probs[mood]}%**)")
        prob_df = pd.DataFrame({"Mood": list(probs.keys()), "Confidence (%)": list(probs.values())})
        st.plotly_chart(px.bar(prob_df, x="Mood", y="Confidence (%)", template="plotly_dark", color_discrete_sequence=["#1DB954"]), width="stretch")

    # ---------------- MODULE 5 ----------------
    elif page == "🎼 Genre Classification":
        st.title("Music Genre Classification & Evaluation")
        eval_res = evaluate_all()
        c1, c2 = st.columns(2)
        c1.metric("Genre Model Accuracy", f"{eval_res['genre_report']['accuracy']*100:.1f}%")
        c2.metric("Mood Model Accuracy", f"{eval_res['mood_report']['accuracy']*100:.1f}%")

        fig_cm = px.imshow(
            eval_res["genre_confusion"],
            x=eval_res["genre_classes"],
            y=eval_res["genre_classes"],
            text_auto=True,
            color_continuous_scale="Greens",
            title="Genre Classification Confusion Matrix",
            template="plotly_dark",
        )
        st.plotly_chart(fig_cm, width="stretch")

    # ---------------- MODULE 6 ----------------
    elif page == "📝 Smart Playlist Generator":
        st.title("Smart Playlist Generator")
        c1, c2, c3, c4 = st.columns(4)
        preset = c1.selectbox("Activity Preset", ["Gym", "Travel", "Study", "Relaxation", "Custom"])
        genre = c2.selectbox("Genre Filter", ["All"] + sorted(df["genre"].unique().tolist()))
        mood = c3.selectbox("Mood Filter", ["All"] + sorted(df["mood"].unique().tolist()))
        limit = c4.slider("Playlist Size", 5, 20, 10)

        pl_df = generate_smart_playlist(df, preset=preset, genre=genre, mood=mood, limit=limit)
        st.dataframe(pl_df[["title", "artist", "genre", "mood", "tempo", "energy", "popularity"]], width="stretch", hide_index=True)

        pl_name = st.text_input("Save playlist name", value=f"My {preset} Mix")
        if st.button("Save Playlist to Database"):
            pid = save_playlist(pl_name, preset, f"Generated with genre={genre}, mood={mood}", pl_df["id"].tolist())
            st.success(f"Playlist '{pl_name}' saved (ID: {pid}).")

    # ---------------- MODULE 7 ----------------
    elif page == "🟢 Spotify Integration":
        st.title("Spotify Integration (Optional OAuth)")
        client = SpotifyClient()
        if not client.is_configured():
            st.warning(
                "Spotify API credentials are not configured in `.env`. "
                "MUSICIQ continues to operate in full local mode using the SQLite/MySQL dataset."
            )
            st.markdown(
                """
                To enable optional Spotify OAuth:
                1. Create an app in the **Spotify Developer Dashboard**.
                2. Copy `.env.example` to `.env` and set `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET`.
                3. Set the Redirect URI to `http://localhost:8501`.
                """
            )
        else:
            auth_url = client.get_authorization_url()
            st.success("Spotify credentials detected!")
            st.markdown(f"[Authorize with Spotify]({auth_url})")
            code = st.text_input("Paste the `code` query parameter after login:")
            if st.button("Import Recently Played") and code:
                try:
                    token_info = client.exchange_code_for_token(code)
                    tracks = client.get_recently_played(token_info["access_token"])
                    st.dataframe(pd.DataFrame(tracks), width="stretch", hide_index=True)
                except Exception as exc:
                    st.error(f"Spotify API error: {exc}")


if __name__ == "__main__":
    main()