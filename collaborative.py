
# CineMatch: Collaborative Filtering
# Item-Based Movie Recommendation System

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load datasets

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/cleaned_ratings.csv")

print("Datasets loaded successfully!")

# 2. Create User-Movie Rating Matrix

rating_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
)

print("\nRating matrix created!")
print("Users:", rating_matrix.shape[0])
print("Movies:", rating_matrix.shape[1])

# 3. Calculate Movie Similarities

# Transpose so each movie is compared
# using the ratings it received from users

movie_user_matrix = rating_matrix.T.fillna(0)

similarity_matrix = cosine_similarity(
    movie_user_matrix
)

movie_similarity = pd.DataFrame(
    similarity_matrix,
    index=rating_matrix.columns,
    columns=rating_matrix.columns
)

print("\nMovie similarity matrix created!")

# 4. Create Recommendation Function

def recommend_for_user(user_id, number_of_recommendations=10):

    if user_id not in rating_matrix.index:
        print("User ID not found!")
        return

    # Get the user's existing ratings
    user_ratings = rating_matrix.loc[user_id].dropna()

    if user_ratings.empty:
        print("This user has no ratings yet.")
        return

    # Calculate recommendation scores
    scores = movie_similarity[user_ratings.index].dot(
        user_ratings
    )

    # Normalize scores by total similarity
    similarity_totals = movie_similarity[
        user_ratings.index
    ].sum(axis=1)

    scores = scores / similarity_totals.replace(0, np.nan)

    # Exclude movies the user has already rated
    scores = scores.drop(user_ratings.index)

    # Get the highest scoring movies
    top_recommendations = scores.nlargest(
        number_of_recommendations
    )

    # Match movie IDs with movie titles
    recommendations = movies[
        movies["movieId"].isin(top_recommendations.index)
    ].copy()

    recommendations["score"] = recommendations[
        "movieId"
    ].map(top_recommendations)

    recommendations = recommendations.sort_values(
        by="score",
        ascending=False
    )

    print(f"\nRecommendations for User {user_id}")
    print("=" * 50)

    print(
        recommendations[
            ["title", "genres", "score"]
        ].to_string(index=False)
    )

    return recommendations

# 5. Test the Model

if __name__ == "__main__":

    recommend_for_user(user_id=1)
