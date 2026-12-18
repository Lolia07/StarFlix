
# ============================================================
# STARFLIX - Movie Recommendation Web App
# Content-Based Movie Recommendation using TF-IDF + Cosine Similarity
# ============================================================

from pathlib import Path
import html

import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="StarFlix | Movie Recommendations",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# DATASET PATH - DEPLOYMENT FIX
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MOVIES_PATH = DATA_DIR / "movies.csv"


# ============================================================
# PINK STARFLIX DESIGN
# ============================================================

st.html("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

    .stApp {
        background: linear-gradient(135deg, #fff7fb 0%, #fdf0f7 45%, #f8f0ff 100%);
        font-family: 'DM Sans', sans-serif;
    }

    h1, h2, h3 {
        font-family: 'Playfair Display', serif !important;
        color: #6d2857 !important;
    }

    p, label, span {
        color: #62475b;
    }

    .hero {
        padding: 45px 30px;
        border-radius: 28px;
        background: linear-gradient(120deg, #e9a5ca, #c7a8ed);
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 12px 35px rgba(154, 93, 139, 0.15);
    }

    .hero h1 {
        color: white !important;
        font-size: 52px;
        margin-bottom: 10px;
    }

    .hero p {
        color: white !important;
        font-size: 18px;
        margin-bottom: 0;
    }

    .feature-card {
        background: rgba(255,255,255,0.85);
        border: 1px solid #f2d6e8;
        border-radius: 20px;
        padding: 24px;
        text-align: center;
        min-height: 140px;
        box-shadow: 0 6px 20px rgba(120, 60, 100, 0.06);
    }

    .feature-card h3 {
        font-size: 20px;
        margin-top: 5px;
    }

    .feature-card p {
        font-size: 14px;
    }

    .movie-card {
        background: white;
        border: 1px solid #f0d5e7;
        border-radius: 18px;
        padding: 18px;
        margin-bottom: 15px;
        box-shadow: 0 5px 18px rgba(120, 60, 100, 0.08);
        min-height: 145px;
    }

    .movie-title {
        font-family: 'Playfair Display', serif;
        color: #7b3566;
        font-size: 18px;
        font-weight: bold;
        margin-bottom: 10px;
    }

    .genre-tag {
        display: inline-block;
        background: #f8e3f1;
        color: #8a4775;
        border-radius: 20px;
        padding: 5px 10px;
        font-size: 12px;
        margin: 3px;
    }

    .section-heading {
        font-family: 'Playfair Display', serif;
        color: #6d2857;
        font-size: 30px;
        margin-top: 20px;
        margin-bottom: 15px;
    }

    .result-banner {
        background: linear-gradient(120deg, #f5d7eb, #e9dcfa);
        border-radius: 18px;
        padding: 20px;
        margin: 15px 0 25px 0;
        color: #6d2857;
    }

    .footer {
        text-align: center;
        padding: 30px;
        color: #956d8b;
        font-size: 13px;
    }

    div[data-baseweb="select"] > div {
        border-radius: 12px;
        border-color: #e6bcd8;
    }

    div[data-testid="stSlider"] {
        padding-top: 10px;
    }

    div.stButton > button {
        background: linear-gradient(120deg, #d77fb4, #b28be0);
        color: white;
        border: none;
        border-radius: 14px;
        padding: 12px 25px;
        font-weight: bold;
        width: 100%;
    }

    div.stButton > button:hover {
        background: linear-gradient(120deg, #c56ba2, #9d75d1);
        color: white;
        border: none;
    }
</style>
""")


# ============================================================
# LOAD MOVIE DATASET
# ============================================================

@st.cache_data
def load_movies(path):
    movies = pd.read_csv(path)

    required_columns = {"title", "genres"}

    if not required_columns.issubset(movies.columns):
        raise ValueError(
            "movies.csv must contain at least the columns: title and genres."
        )

    movies = movies.dropna(subset=["title"]).copy()

    movies["genres"] = movies["genres"].fillna("")

    movies["title"] = movies["title"].astype(str)
    movies["genres"] = movies["genres"].astype(str)

    movies = movies.drop_duplicates(subset=["title"])

    movies = movies.reset_index(drop=True)

    return movies


# Check dataset availability before loading

if not MOVIES_PATH.exists():

    st.error("Movie dataset not found.")

    st.write("StarFlix expected the file at:")

    st.code(str(MOVIES_PATH))

    st.write("Make sure your GitHub repository contains:")

    st.code("""
StarFlix/
├── app.py
├── requirements.txt
└── data/
    └── movies.csv
""")

    st.stop()


try:
    movies = load_movies(MOVIES_PATH)

except Exception as e:

    st.error("Unable to load the movie dataset.")

    st.code(str(e))

    st.stop()


# ============================================================
# BUILD RECOMMENDATION MODEL
# ============================================================

@st.cache_resource
def build_model(movie_data):

    tfidf = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b"
    )

    tfidf_matrix = tfidf.fit_transform(movie_data["genres"])

    similarity_matrix = cosine_similarity(tfidf_matrix)

    return similarity_matrix


similarity_matrix = build_model(movies)


# ============================================================
# RECOMMENDATION FUNCTION
# ============================================================

def recommend_movies(movie_title, number=10):

    movie_indices = movies.index[
        movies["title"] == movie_title
    ].tolist()

    if not movie_indices:
        return pd.DataFrame()

    movie_index = movie_indices[0]

    similarity_scores = list(
        enumerate(similarity_matrix[movie_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Exclude the movie selected by the user

    similarity_scores = [
        item for item in similarity_scores
        if item[0] != movie_index
    ]

    top_movies = similarity_scores[:number]

    recommended_indices = [
        item[0] for item in top_movies
    ]

    recommended_movies = movies.iloc[
        recommended_indices
    ].copy()

    recommended_movies["similarity"] = [
        item[1] for item in top_movies
    ]

    return recommended_movies


# ============================================================
# HERO SECTION
# ============================================================

st.html("""
<div class="hero">
    <h1>🎬 StarFlix</h1>
    <p>Find your next favorite movie, one recommendation at a time.</p>
    <p style="font-size:14px; margin-top:12px;">
        Your personal movie discovery experience ✨
    </p>
</div>
""")


# ============================================================
# FEATURE CARDS
# ============================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.html("""
    <div class="feature-card">
        <div style="font-size:30px;">💗</div>
        <h3>Personalized Discovery</h3>
        <p>Discover movies based on the genres you already enjoy.</p>
    </div>
    """)

with col2:
    st.html("""
    <div class="feature-card">
        <div style="font-size:30px;">🎥</div>
        <h3>Movie Similarity</h3>
        <p>Explore films with similar genre characteristics.</p>
    </div>
    """)

with col3:
    st.html("""
    <div class="feature-card">
        <div style="font-size:30px;">✨</div>
        <h3>New Favorites</h3>
        <p>Find something new for your next movie night.</p>
    </div>
    """)


# ============================================================
# RECOMMENDATION SECTION
# ============================================================

st.html("""
<div class="section-heading">
    💕 Find Your Next Favorite
</div>
""")

st.write(
    "Choose a movie you love, and StarFlix will suggest "
    "other movies with similar genres."
)


# Movie selection

movie_titles = sorted(
    movies["title"].unique().tolist()
)

selected_movie = st.selectbox(
    "Choose a movie you enjoy",
    movie_titles,
    index=0
)


# Number of recommendations

number_of_recommendations = st.slider(
    "How many recommendations would you like?",
    min_value=5,
    max_value=20,
    value=10
)


# Recommendation button

if st.button("✨ Find My Movies"):

    recommendations = recommend_movies(
        selected_movie,
        number_of_recommendations
    )

    if recommendations.empty:

        st.warning(
            "Sorry! We couldn't find recommendations for that movie."
        )

    else:

        selected_movie_data = movies[
            movies["title"] == selected_movie
        ].iloc[0]

        selected_genres = selected_movie_data["genres"]

        genre_list = selected_genres.split("|")

        genre_display = ", ".join(
            genre for genre in genre_list
            if genre and genre != "(no genres listed)"
        )

        st.html(f"""
        <div class="result-banner">
            <h3>🌸 Your StarFlix Recommendations</h3>
            <p>
                Because you enjoyed
                <strong>{html.escape(selected_movie)}</strong>,
                we think you might love these movies too!
            </p>
            <p>
                <strong>Genres:</strong>
                {html.escape(genre_display)}
            </p>
        </div>
        """)

        # Display recommendations in 3 columns

        recommendation_columns = st.columns(3)

        for i, (_, movie) in enumerate(
            recommendations.iterrows()
        ):

            movie_title = html.escape(movie["title"])

            movie_genres = movie["genres"].split("|")

            genre_tags = "".join(
                f'<span class="genre-tag">{html.escape(genre)}</span>'
                for genre in movie_genres
                if genre and genre != "(no genres listed)"
            )

            similarity_percentage = round(
                float(movie["similarity"]) * 100,
                1
            )

            with recommendation_columns[i % 3]:

                st.html(f"""
                <div class="movie-card">

                    <div class="movie-title">
                        🎬 {movie_title}
                    </div>

                    <div>
                        {genre_tags}
                    </div>

                    <p style="margin-top:12px; font-size:13px;">
                        <strong>Genre similarity:</strong>
                        {similarity_percentage}%
                    </p>

                </div>
                """)


# ============================================================
# ABOUT STARFLIX
# ============================================================

st.divider()

st.html("""
<div class="section-heading">
    💫 About StarFlix
</div>

<div class="feature-card" style="text-align:left;">

    <p>
        StarFlix is a movie recommendation web application
        built with Python and Streamlit.
    </p>

    <p>
        It uses a content-based recommendation approach
        to identify movies with similar genres.
    </p>

    <p>
        The system uses TF-IDF vectorization to represent
        movie genres and cosine similarity to calculate
        how closely movies match.
    </p>

    <p>
        <strong>Technologies:</strong>
        Python, Pandas, Scikit-learn, Streamlit
    </p>

    <p>
        <strong>Dataset:</strong>
        MovieLens Latest Small
    </p>

</div>
""")


# ============================================================
# FOOTER
# ============================================================

st.html("""
<div class="footer">
    Made with 💗 and Python | StarFlix Movie Recommendation System
    <br>
    Discover your next favorite movie ✨
</div>
""")
