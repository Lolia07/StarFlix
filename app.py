
# StarFlix 🎀 - Movie Recommendation Web App

import streamlit as st
import pandas as pd
import html
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="StarFlix | Your Movie Universe",
    page_icon="🎀",
    layout="wide"
)


# --------------------------------------------------
# 2. WEBSITE DESIGN
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

.stApp {
    background: linear-gradient(
        135deg,
        #fff0f6 0%,
        #ffe0ee 40%,
        #f4e6ff 75%,
        #fff5fa 100%
    );
    color: #572742;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1300px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #a52a68 !important;
    font-family: 'Playfair Display', serif !important;
}

/* Hero banner */

.hero {
    background: linear-gradient(
        120deg,
        #ffb6d5,
        #f4b9f9,
        #ffc9e4
    );
    border: 2px solid white;
    border-radius: 30px;
    padding: 40px 20px;
    text-align: center;
    box-shadow: 0 10px 30px rgba(210,100,160,0.18);
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 60px;
    color: #921957;
    margin-bottom: 5px;
}

.hero h2 {
    color: #76254e;
    font-size: 25px;
}

.hero p {
    color: #70284e;
    font-size: 18px;
}

.sparkles {
    font-size: 25px;
    letter-spacing: 10px;
}

/* Feature cards */

.feature-card {
    background: rgba(255,255,255,0.78);
    border: 1px solid #ffd0e6;
    border-radius: 25px;
    padding: 25px 15px;
    text-align: center;
    box-shadow: 0 6px 18px rgba(210,100,160,0.10);
    min-height: 175px;
    transition: 0.3s;
}

.feature-card:hover {
    transform: translateY(-5px);
}

.feature-icon {
    font-size: 38px;
}

.feature-card h3 {
    font-size: 20px;
}

.feature-card p {
    color: #8a5572;
    font-size: 14px;
}

/* Section headings */

.section-heading {
    font-family: 'Playfair Display', serif;
    color: #a52a68;
    font-size: 28px;
    font-weight: bold;
    margin-top: 30px;
    margin-bottom: 15px;
}

/* Selection boxes */

div[data-baseweb="select"] > div {
    background-color: #fff7fb;
    border: 1px solid #f5a9ce;
    border-radius: 15px;
}

/* Slider */

.stSlider > div > div > div > div {
    background-color: #e7549d;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(
        90deg,
        #f45ca3,
        #c56be8
    );
    color: white;
    border: 1px solid #f7b2d7;
    border-radius: 25px;
    padding: 12px 22px;
    font-weight: bold;
    transition: all 0.25s ease;
    box-shadow: 0 5px 15px rgba(220,80,160,0.18);
}

.stButton > button:hover {
    color: white;
    transform: translateY(-3px);
    box-shadow: 0 8px 20px rgba(220,80,160,0.3);
}

/* Movie cards */

.movie-card {
    background: linear-gradient(
        180deg,
        #ffffff,
        #fff0f7
    );
    border: 1px solid #ffc8e3;
    border-radius: 22px;
    padding: 20px 12px;
    text-align: center;
    min-height: 230px;
    box-shadow: 0 7px 20px rgba(210,100,160,0.12);
    transition: 0.3s;
    overflow-wrap: anywhere;
}

.movie-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 12px 25px rgba(210,100,160,0.2);
}

.movie-icon {
    font-size: 40px;
    margin-bottom: 12px;
}

.movie-title {
    font-family: 'Playfair Display', serif;
    font-size: 17px;
    font-weight: bold;
    color: #a52a68;
    margin-bottom: 12px;
}

.movie-description {
    font-size: 13px;
    color: #98627f;
    margin-bottom: 12px;
}

.genre-tag {
    display: inline-block;
    background: #ffe0ef;
    color: #a52a68;
    padding: 5px 9px;
    margin: 3px;
    border-radius: 15px;
    font-size: 11px;
}

/* Results banner */

.results-banner {
    background: linear-gradient(
        90deg,
        #ffd1e8,
        #f0d4ff
    );
    border: 1px solid white;
    border-radius: 22px;
    padding: 20px;
    text-align: center;
    margin-top: 25px;
    margin-bottom: 25px;
}

/* Footer */

.footer {
    background: rgba(255,255,255,0.7);
    border: 1px solid #ffd0e6;
    border-radius: 25px;
    text-align: center;
    padding: 25px;
    color: #a45a85;
    font-size: 14px;
    margin-top: 40px;
}

.footer h3 {
    color: #a52a68;
}

/* Hide Streamlit branding */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD MOVIE DATA
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

@st.cache_data
def load_movies():

    movies_path = DATA_DIR / "movies.csv"

    if not movies_path.exists():
        st.error(
            "Movie dataset not found. Make sure your GitHub repository "
            "contains a data folder with movies.csv inside it."
        )
        st.stop()

    movies = pd.read_csv(movies_path)
    movies["genres"] = movies["genres"].fillna("")

    return movies


movies = load_movies()


# --------------------------------------------------
# 4. BUILD THE SIMILARITY MODEL
# --------------------------------------------------

@st.cache_resource
def build_model(movies):

    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b"
    )

    genre_matrix = vectorizer.fit_transform(
        movies["genres"]
    )

    similarity_matrix = cosine_similarity(
        genre_matrix
    )

    return similarity_matrix


similarity_matrix = build_model(movies)


# --------------------------------------------------
# 5. RECOMMENDATION FUNCTION
# --------------------------------------------------

def recommend_movies(movie_title, number=10):

    movie_index = movies[
        movies["title"] == movie_title
    ].index[0]

    similarity_scores = list(
        enumerate(similarity_matrix[movie_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similar_indices = [
        index
        for index, score in similarity_scores[1:number + 1]
    ]

    return movies.iloc[similar_indices]


# --------------------------------------------------
# 6. HERO SECTION
# --------------------------------------------------

st.html("""
<div class="hero">

    <h1>🎀 StarFlix 🎀</h1>

    <h2>Your next cinematic obsession awaits 💕</h2>

    <p>
        Discover movies that match your taste, mood, and vibe.
    </p>

    <div class="emojis">
        🍿 🎞️ ✨
    </div>

</div>
""")


# --------------------------------------------------
# 7. FEATURE CARDS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:

    st.html("""
    <div class="feature-card">
        <div class="feature-icon">🎬</div>
        <h3>Your Movie Universe</h3>
        <p>Explore a world filled with amazing movies.</p>
    </div>
    """)

with col2:

    st.html("""
    <div class="feature-card">
        <div class="feature-icon">💗</div>
        <h3>Your Personal Taste</h3>
        <p>Find movies similar to the ones you already love.</p>
    </div>
    """)

with col3:

    st.html("""
    <div class="feature-card">
        <div class="feature-icon">✨</div>
        <h3>Smart Recommendations</h3>
        <p>Discover your next favorite film effortlessly.</p>
    </div>
    """)


# --------------------------------------------------
# 8. MOVIE SELECTION
# --------------------------------------------------

st.html("""
<div class="section-heading">
    💌 Let's Find Your Next Favorite Movie
</div>
""")

st.write(
    "Choose a movie you already love, and StarFlix "
    "will find films with similar genres."
)

movie_list = movies["title"].sort_values().tolist()

selected_movie = st.selectbox(
    "🎥 Select a movie you enjoy:",
    movie_list
)

number_of_recommendations = st.slider(
    "⭐ How many recommendations would you like?",
    min_value=5,
    max_value=20,
    value=10
)


# --------------------------------------------------
# 9. RECOMMENDATION BUTTON
# --------------------------------------------------

st.markdown("<br>", unsafe_allow_html=True)

recommend_button = st.button(
    "✨ Find My Recommendations ✨",
    use_container_width=True
)


# --------------------------------------------------
# 10. DISPLAY RECOMMENDATIONS
# --------------------------------------------------

if recommend_button:

    recommendations = recommend_movies(
        selected_movie,
        number_of_recommendations
    )

    safe_selected_movie = html.escape(selected_movie)

    st.html(f"""
    <div class="results-banner">
        <h2>🎀 Your Movie Matches 🎀</h2>
        <p>
            Because you love {safe_selected_movie},
            here are some films you might enjoy! 💕
        </p>
    </div>
    """)

    movie_emojis = [
        "🎬", "🍿", "💗", "🌸", "⭐",
        "🎭", "✨", "🦋", "🎞️", "💌"
    ]

    for start in range(0, len(recommendations), 5):

        row_movies = recommendations.iloc[start:start + 5]

        columns = st.columns(5)

        for i, (_, movie) in enumerate(row_movies.iterrows()):

            with columns[i]:

                safe_title = html.escape(movie["title"])

                genres = movie["genres"].split("|")

                genre_html = "".join(
                    f'<span class="genre-tag">{html.escape(genre)}</span>'
                    for genre in genres[:3]
                    if genre
                )

                emoji = movie_emojis[
                    (start + i) % len(movie_emojis)
                ]

                st.html(f"""
                <div class="movie-card">

                    <div class="movie-icon">
                        {emoji}
                    </div>

                    <div class="movie-title">
                        {safe_title}
                    </div>

                    <div class="movie-description">
                        Your next movie night pick 💕
                    </div>

                    {genre_html}

                </div>
                """)


# --------------------------------------------------
# 11. ABOUT STARFLIX
# --------------------------------------------------

with st.expander("💌 About StarFlix"):

    st.write("""
    StarFlix is a movie recommendation web application
    built using Python and machine learning techniques.

    It uses TF-IDF vectorization and cosine similarity
    to recommend films with similar genres.

    **Technologies used:**

    - Python
    - Pandas
    - Scikit-learn
    - TF-IDF Vectorization
    - Cosine Similarity
    - Streamlit

    StarFlix currently uses content-based recommendations.
    Its recommendations are based on movie genre similarity,
    rather than individual viewing history.
    """)


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.html("""
<div class="footer">

    <h3>💗 StarFlix 💗</h3>

    <p>
        Powered by Python, Machine Learning, and Your Taste ✨
    </p>


</div>
""")
