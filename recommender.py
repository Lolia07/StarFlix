
# CineMatch: Content-Based Movie Recommender

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

# 1. Load movie dataset

movies = pd.read_csv("data/movies.csv")

# 2. Prepare movie genres

movies["genres"] = movies["genres"].fillna("")

# Convert genres into numerical features
vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b\w+\b"
)

genre_matrix = vectorizer.fit_transform(
    movies["genres"]
)

print("Movie genre features created!")
print("Number of movies:", genre_matrix.shape[0])
print("Number of genre features:", genre_matrix.shape[1])

# 3. Train similarity model

model = NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)

model.fit(genre_matrix)

print("Movie similarity model trained!")

# 4. Create recommendation function

def recommend_movies(movie_title, number_of_recommendations=10):

    # Find the movie in the dataset
    matches = movies[
        movies["title"].str.lower() == movie_title.lower()
    ]

    if matches.empty:
        print("Movie not found. Check the title and year.")
        return

    movie_index = matches.index[0]

    # Find similar movies
    distances, indices = model.kneighbors(
        genre_matrix[movie_index],
        n_neighbors=number_of_recommendations + 1
    )

    # Display recommendations
    recommendations = movies.iloc[indices[0][1:]]

    print(f"\nMovies similar to: {movie_title}")
    print("=" * 50)

    for title in recommendations["title"]:
        print(title)

    return recommendations

# 5. Test the recommendation system

if __name__ == "__main__":

    recommend_movies("Toy Story (1995)")
