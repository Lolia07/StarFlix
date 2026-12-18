
# CineMatch: Movie Recommendation System
# Stage 1: Exploratory Data Analysis (EDA)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 50)
print("WELCOME TO StarFlix")
print("Movie Recommendation System")
print("=" * 50)

# 1. Load the datasets

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

print("\nDATASETS LOADED SUCCESSFULLY!")

# 2. Explore the datasets

print("\nMOVIES DATASET")
print(movies.head())

print("\nRATINGS DATASET")
print(ratings.head())

print("\nDataset Dimensions:")
print("Number of movies:", movies.shape[0])
print("Number of ratings:", ratings.shape[0])
print("Number of columns in movies:", movies.shape[1])
print("Number of columns in ratings:", ratings.shape[1])

# 3. Check for missing values

print("\nMISSING VALUES IN MOVIES")
print(movies.isnull().sum())

print("\nMISSING VALUES IN RATINGS")
print(ratings.isnull().sum())

# 4. Explore rating statistics

print("\nRATING STATISTICS")
print(ratings["rating"].describe())

average_rating = ratings["rating"].mean()

print("\nOverall Average Movie Rating:", round(average_rating, 2))

# 5. Find the most popular movies

movie_ratings = ratings.groupby("movieId").agg(
    average_rating=("rating", "mean"),
    number_of_ratings=("rating", "count")
)

# Merge movie information with rating statistics
movie_ratings = movie_ratings.merge(
    movies,
    on="movieId"
)

# Only consider movies with at least 50 ratings
popular_movies = movie_ratings[
    movie_ratings["number_of_ratings"] >= 50
]

# Sort by average rating
top_movies = popular_movies.sort_values(
    by="average_rating",
    ascending=False
)

print("\nTOP 10 MOVIES BY AVERAGE RATING")
print(
    top_movies[
        ["title", "average_rating", "number_of_ratings"]
    ].head(10)
)

# 6. Explore movie genres

genres = movies["genres"].str.split("|").explode()

genre_counts = genres.value_counts()

# Remove movies without a listed genre
genre_counts = genre_counts.drop(
    "(no genres listed)",
    errors="ignore"
)

print("\nMOVIE GENRE COUNTS")
print(genre_counts)

# 7. Visualize movie ratings

plt.figure(figsize=(8, 5))

sns.histplot(
    ratings["rating"],
    bins=10,
    kde=False
)

plt.title("Distribution of Movie Ratings")
plt.xlabel("Rating")
plt.ylabel("Number of Ratings")

plt.tight_layout()
plt.show()

# 8. Visualize the most common genres

plt.figure(figsize=(10, 6))

genre_counts.head(10).sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Most Common Movie Genres")
plt.xlabel("Number of Movies")
plt.ylabel("Genre")

plt.tight_layout()
plt.show()

# 9. Visualize the highest-rated movies

plt.figure(figsize=(10, 6))

top_10 = top_movies.head(10).sort_values(
    by="average_rating"
)

sns.barplot(
    data=top_10,
    x="average_rating",
    y="title"
)

plt.title("Top 10 Highest-Rated Movies")
plt.xlabel("Average Rating (minimum 50 ratings)")
plt.ylabel("Movie")

plt.tight_layout()
plt.show()

# 10. Finish

print("\nEDA COMPLETED!")
print("You have successfully explored the MovieLens dataset.")


# 11. Popularity vs Rating Analysis

print("\nPOPULARITY VS RATING ANALYSIS")

# Calculate the average rating and number of ratings per movie
movie_stats = ratings.groupby("movieId").agg(
    average_rating=("rating", "mean"),
    rating_count=("rating", "count")
)

# Add movie titles
movie_stats = movie_stats.merge(
    movies,
    on="movieId"
)

# Find the 10 most popular movies by number of ratings
most_popular = movie_stats.sort_values(
    by="rating_count",
    ascending=False
).head(10)

print("\nTOP 10 MOST POPULAR MOVIES")
print(
    most_popular[
        ["title", "average_rating", "rating_count"]
    ]
)

# Compare popularity and average rating visually
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=movie_stats,
    x="rating_count",
    y="average_rating",
    alpha=0.5
)

plt.title("Movie Popularity vs Average Rating")
plt.xlabel("Number of User Ratings")
plt.ylabel("Average Movie Rating")

plt.tight_layout()
plt.show()
