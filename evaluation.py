
# CineMatch: Model Evaluation
# Evaluating Collaborative Filtering

import pandas as pd
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

# 1. Load the ratings dataset

ratings = pd.read_csv("data/cleaned_ratings.csv")
movies = pd.read_csv("data/movies.csv")

print("Dataset loaded successfully!")

# 2. Split ratings into training and testing

# Keep 80% of each user's ratings for training
# and 20% for testing

test = ratings.groupby("userId", group_keys=False).sample(
    frac=0.2,
    random_state=42
)

train = ratings.drop(test.index)

print("\nTraining ratings:", len(train))
print("Testing ratings:", len(test))

# 3. Create training rating matrix

train_matrix = train.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
)

# 4. Calculate movie similarities

movie_user_matrix = train_matrix.T.fillna(0)

similarity = cosine_similarity(movie_user_matrix)

movie_similarity = pd.DataFrame(
    similarity,
    index=train_matrix.columns,
    columns=train_matrix.columns
)

# 5. Create recommendation function

def recommend_movies(user_id, top_n=10):

    if user_id not in train_matrix.index:
        return []

    user_ratings = train_matrix.loc[user_id].dropna()

    # Similarity-based recommendation scores
    scores = movie_similarity[user_ratings.index].dot(
        user_ratings
    )

    # Normalize scores
    similarity_sum = movie_similarity[
        user_ratings.index
    ].sum(axis=1)

    scores = scores / similarity_sum.replace(0, np.nan)

    # Exclude movies already rated in training
    scores = scores.drop(user_ratings.index)

    return scores.nlargest(top_n).index.tolist()

# 6. Evaluate Precision@10 and Recall@10

precision_scores = []
recall_scores = []

# Movies rated 4 or higher are considered relevant
relevant_threshold = 4.0

for user_id in test["userId"].unique():

    # Actual relevant movies in test data
    actual_movies = set(
        test[
            (test["userId"] == user_id) &
            (test["rating"] >= relevant_threshold)
        ]["movieId"]
    )

    # Skip users without relevant test movies
    if not actual_movies:
        continue

    # Generate recommendations
    recommendations = recommend_movies(user_id, top_n=10)

    # Find recommended movies the user actually liked
    hits = len(set(recommendations) & actual_movies)

    precision = hits / 10
    recall = hits / len(actual_movies)

    precision_scores.append(precision)
    recall_scores.append(recall)

# 7. Display evaluation results

if precision_scores:

    print("\nMODEL EVALUATION RESULTS")
    print("=" * 40)

    print(
        "Precision@10:",
        round(np.mean(precision_scores), 4)
    )

    print(
        "Recall@10:",
        round(np.mean(recall_scores), 4)
    )

    print(
        "Evaluated users:",
        len(precision_scores)
    )

else:
    print("No users available for evaluation.")

print("\nEvaluation completed!")
