# Movie Recommendation System

A simple movie recommender built with pandas and scikit-learn. It supports two
approaches:

- **Content-based filtering** — recommends movies with similar genres to one
  you already liked (using a bag-of-words vector on genres + cosine similarity).
- **Collaborative filtering** — recommends movies based on what *similar users*
  rated highly (user-based, cosine similarity on the ratings matrix).

This was built as a learning project to understand how basic recommendation
engines work under the hood, without relying on a big library like `surprise`.

## Project structure

```
movie-recommender-system/
├── data/
│   ├── movies.csv       # movieId, title, genres
│   └── ratings.csv      # userId, movieId, rating
├── recommender.py        # main script with both recommenders
├── requirements.txt
└── README.md
```

## How it works

### Content-based
1. Genres like `Action|Adventure|Sci-Fi` get turned into a bag-of-words vector.
2. Cosine similarity is computed between every pair of movies.
3. Given a movie title, it returns the most similar movies by genre overlap.

### Collaborative filtering
1. Ratings are pivoted into a user × movie matrix.
2. Cosine similarity is computed between users based on shared ratings.
3. For a given user, the ratings of their most similar users are combined
   (weighted by similarity) to score movies they haven't seen yet.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python recommender.py
```

Or use it in your own code:

```python
from recommender import MovieRecommender

rec = MovieRecommender()

# content-based
rec.recommend_by_content("Star Wars", top_n=5)

# collaborative filtering
rec.recommend_by_collab(user_id=1, top_n=5)
```

## Example output

```
CONTENT-BASED: movies similar to 'Star Wars'
            title                         genres  similarity
0         Jumanji       Adventure|Fantasy|Family       0.577
1       GoldenEye      Action|Adventure|Thriller       0.577
2   Jurassic Park      Adventure|Sci-Fi|Thriller       0.577
...

COLLABORATIVE FILTERING: recommendations for user 1
   movieId                     title                            genres
0       19  The Shawshank Redemption                             Drama
1       25                  The Mask             Action|Comedy|Fantasy
...
```

## Dataset

The dataset here is a small, synthetic one (30 movies, 15 users) loosely
modeled after the MovieLens format so it's easy to run instantly. To try it
with real data, drop in the [MovieLens](https://grouplens.org/datasets/movielens/)
`movies.csv` and `ratings.csv` files instead — the code works the same way,
just slower on the similarity computation for larger datasets.

## Possible improvements

- Add item-based collaborative filtering
- Use TF-IDF instead of raw counts for genres
- Combine content-based + collaborative scores into a hybrid recommender
- Handle the cold-start problem for new users/movies
- Swap the CSV files for a real database
