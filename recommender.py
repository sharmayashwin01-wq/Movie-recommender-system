"""
Movie Recommendation System
----------------------------
A simple movie recommender that works two ways:
  1. Content-based filtering  -> recommends movies similar in genre to one you liked
  2. Collaborative filtering  -> recommends movies liked by users similar to you

Dataset is a small synthetic set (data/movies.csv, data/ratings.csv) loosely
modeled after the MovieLens format, just scaled down so it's easy to run
and understand without downloading anything.

Author: you :)
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommender:
    def __init__(self, movies_path="data/movies.csv", ratings_path="data/ratings.csv"):
        self.movies = pd.read_csv(movies_path)
        self.ratings = pd.read_csv(ratings_path)

        # precompute the stuff both recommenders need
        self._build_content_model()
        self._build_collab_model()

    # ------------------------------------------------------------------
    # CONTENT-BASED FILTERING
    # ------------------------------------------------------------------
    def _build_content_model(self):
        """
        Turns the genre string of each movie ("Action|Comedy|Thriller")
        into a bag-of-words vector, then computes similarity between
        every pair of movies. This lets us answer: "which movies have
        the most similar genre mix to movie X?"
        """
        # replace | with spaces so CountVectorizer treats each genre as a word
        genre_text = self.movies["genres"].str.replace("|", " ", regex=False)

        vectorizer = CountVectorizer(token_pattern=r"[A-Za-z\-]+")
        genre_matrix = vectorizer.fit_transform(genre_text)

        self.content_sim = cosine_similarity(genre_matrix)
        self.title_to_index = pd.Series(self.movies.index, index=self.movies["title"])

    def recommend_by_content(self, title, top_n=5):
        """Given a movie title the user liked, return similar movies (by genre)."""
        if title not in self.title_to_index:
            print(f"'{title}' not found in the dataset.")
            return pd.DataFrame()

        idx = self.title_to_index[title]
        sim_scores = list(enumerate(self.content_sim[idx]))

        # sort by similarity, skip the first one since that's the movie itself
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n + 1]

        movie_indices = [i for i, score in sim_scores]
        result = self.movies.iloc[movie_indices][["title", "genres"]].copy()
        result["similarity"] = [round(score, 3) for i, score in sim_scores]
        return result.reset_index(drop=True)

    # ------------------------------------------------------------------
    # COLLABORATIVE FILTERING (user-based)
    # ------------------------------------------------------------------
    def _build_collab_model(self):
        """
        Builds a user x movie ratings matrix, and computes similarity
        between users based on how they rated things in common.
        Missing ratings are filled with 0 (works fine for cosine sim
        on this small dataset).
        """
        self.user_movie_matrix = self.ratings.pivot_table(
            index="userId", columns="movieId", values="rating"
        ).fillna(0)

        self.user_sim = cosine_similarity(self.user_movie_matrix)
        self.user_sim_df = pd.DataFrame(
            self.user_sim,
            index=self.user_movie_matrix.index,
            columns=self.user_movie_matrix.index,
        )

    def recommend_by_collab(self, user_id, top_n=5, k_neighbors=3):
        """
        Recommend movies for a user based on what similar users liked.
        Basic idea:
          1. find the k most similar users
          2. average their ratings, weighted by how similar they are
          3. recommend the highest scoring movies the target user hasn't seen yet
        """
        if user_id not in self.user_movie_matrix.index:
            print(f"User {user_id} not found.")
            return pd.DataFrame()

        # most similar users (excluding the user themselves)
        similar_users = (
            self.user_sim_df[user_id]
            .drop(index=user_id)
            .sort_values(ascending=False)
            .head(k_neighbors)
        )

        movies_seen = self.user_movie_matrix.loc[user_id]
        already_rated = movies_seen[movies_seen > 0].index

        weighted_scores = pd.Series(dtype=float)
        for other_user, sim_score in similar_users.items():
            if sim_score <= 0:
                continue
            other_ratings = self.user_movie_matrix.loc[other_user]
            weighted_scores = weighted_scores.add(other_ratings * sim_score, fill_value=0)

        if weighted_scores.empty:
            return pd.DataFrame()

        # drop movies the user already rated, then sort
        weighted_scores = weighted_scores.drop(index=already_rated, errors="ignore")
        top_movie_ids = weighted_scores.sort_values(ascending=False).head(top_n).index

        result = self.movies[self.movies["movieId"].isin(top_movie_ids)][["movieId", "title", "genres"]]
        result = result.set_index("movieId").loc[top_movie_ids].reset_index()
        return result


def main():
    rec = MovieRecommender()

    print("=" * 60)
    print("CONTENT-BASED: movies similar to 'Star Wars'")
    print("=" * 60)
    print(rec.recommend_by_content("Star Wars", top_n=5))

    print("\n" + "=" * 60)
    print("COLLABORATIVE FILTERING: recommendations for user 1")
    print("=" * 60)
    print(rec.recommend_by_collab(user_id=1, top_n=5))


if __name__ == "__main__":
    main()
