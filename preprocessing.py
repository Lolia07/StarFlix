# StarFlix: Movie Data Preprocessing

import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Load the datasets

movies = pd.read_csv(DATA_DIR / "movies.csv")
ratings = pd.read_csv(DATA_DIR / "ratings.csv")

print("Original ratings dataset:")
print(ratings.head())

# 1. Check for missing values

print("\nMissing values:")
print(ratings.isnull().sum())

# 2. Remove duplicate ratings

ratings = ratings.drop_duplicates(subset=["userId", "movieId"])

print("\nDataset after removing duplicates:")
print(ratings.shape)

# 3. Check rating values

print("\nUnique rating values:")
print(sorted(ratings["rating"].unique()))

# 4. Calculate user activity

user_rating_counts = ratings.groupby("userId")["rating"].count()

print("\nUser rating statistics:")
print(user_rating_counts.describe())

# 5. Calculate movie popularity

movie_rating_counts = ratings.groupby("movieId")["rating"].count()

print("\nMovie rating statistics:")
print(movie_rating_counts.describe())

# 6. Create user-movie matrix

user_movie_matrix = ratings.pivot(
    index="userId",
    columns="movieId",
    values="rating"
)

print("\nUser-Movie Matrix:")
print(user_movie_matrix.head())
print("\nMatrix dimensions:")
print(user_movie_matrix.shape)

# 7. Save cleaned data

ratings.to_csv(DATA_DIR / "cleaned_ratings.csv", index=False)

print("\nCleaned ratings saved successfully!")
print("\nPREPROCESSING COMPLETED!")
