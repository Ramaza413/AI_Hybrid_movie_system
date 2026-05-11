"""
Machine Learning Module
  1. KMeansClusterer  – groups movies by feature similarity
  2. ANNPredictor     – simple 3-layer neural net to predict user rating
"""
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List


#Genre vocabulary for encoding
GENRE_VOCAB = [
    "Action","Adventure","Animation","Biography","Comedy","Crime",
    "Drama","Family","Fantasy","History","Horror","Music","Musical",
    "Mystery","Romance","Sci-Fi","Sport","Thriller","War","Western",
    "Persian","Portuguese"
]

def _encode_genres(genre_str: str) -> np.ndarray:
    """Multi-hot encode genres."""
    genres = set(genre_str.split('|'))
    return np.array([1.0 if g in genres else 0.0 for g in GENRE_VOCAB])

def _movie_features(row: pd.Series) -> np.ndarray:
    """Build feature vector: [year_norm, rating_norm, duration_norm, *genre_onehot]"""
    year_norm = (row['year'] - 1930) / (2024 - 1930)
    rating_norm = row['rating'] / 10.0
    duration_norm = row['duration'] / 250.0
    genre_vec = _encode_genres(row['genres'])
    return np.concatenate([[year_norm, rating_norm, duration_norm], genre_vec])


# K-Means
class KMeansClusterer:
    """
    Simple K-Means implementation from scratch (no sklearn dependency for core logic).
    k=5 clusters over movie feature space.
    """

    def __init__(self, movies_df: pd.DataFrame, k: int = 5, max_iter: int = 50):
        self.movies = movies_df.copy()
        self.k = k
        self.max_iter = max_iter
        self.centroids = None

    def _init_centroids(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(X), self.k, replace=False)
        return X[indices].copy()

    def _assign(self, X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        dists = np.linalg.norm(X[:, None] - centroids[None, :], axis=2)
        return np.argmin(dists, axis=1)

    def _update(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        centroids = np.zeros((self.k, X.shape[1]))
        for i in range(self.k):
            members = X[labels == i]
            if len(members) > 0:
                centroids[i] = members.mean(axis=0)
        return centroids

    def fit_predict(self, user_constraints: Dict[str, Any]) -> Tuple[np.ndarray, int]:
        """Fit K-Means and identify which cluster matches the user."""
        X = np.array([_movie_features(row) for _, row in self.movies.iterrows()])
        centroids = self._init_centroids(X)
        labels = np.zeros(len(X), dtype=int)

        for _ in range(self.max_iter):
            new_labels = self._assign(X, centroids)
            if np.all(new_labels == labels):
                break
            labels = new_labels
            centroids = self._update(X, labels)

        self.centroids = centroids

        # Build a fake user vector from constraints
        genres = user_constraints.get('genres', [])
        yr = user_constraints.get('year_range', (2000, 2024))
        dur = user_constraints.get('duration_range', (90, 150))
        rating = user_constraints.get('min_rating', 7.0)

        yr_mid = ((yr[0] + yr[1]) / 2 - 1930) / (2024 - 1930)
        dur_mid = ((dur[0] + dur[1]) / 2) / 250.0
        rating_norm = rating / 10.0
        genre_str = '|'.join(genres) if genres else 'Drama'
        genre_vec = _encode_genres(genre_str)
        user_vec = np.concatenate([[yr_mid, rating_norm, dur_mid], genre_vec])

        user_cluster = int(np.argmin(np.linalg.norm(centroids - user_vec, axis=1)))
        return labels, user_cluster


# ─── Simple ANN ─────────────────────────────────────────────────────────────────
class ANNPredictor:
    """
    3-layer feedforward neural network: input(25) → hidden(16) → hidden(8) → output(1)
    Trained with synthetic gradient updates (simulated training for demo purposes).
    Predicts a personalised rating (1–10) for each movie.
    """

    def __init__(self):
        rng = np.random.default_rng(99)
        input_dim = 3 + len(GENRE_VOCAB)  # 25

        # Xavier-initialised weights
        self.W1 = rng.standard_normal((input_dim, 16)) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(16)
        self.W2 = rng.standard_normal((16, 8)) * np.sqrt(2.0 / 16)
        self.b2 = np.zeros(8)
        self.W3 = rng.standard_normal((8, 1)) * np.sqrt(2.0 / 8)
        self.b3 = np.zeros(1)

        # Pre-train on synthetic data to get sensible range
        self._pretrain()

    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    def _sigmoid(self, x: np.ndarray) -> float:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def _forward(self, x: np.ndarray) -> float:
        h1 = self._relu(x @ self.W1 + self.b1)
        h2 = self._relu(h1 @ self.W2 + self.b2)
        out = self._sigmoid(h2 @ self.W3 + self.b3)
        return float(out[0])

    def _pretrain(self):
        """
        Simulate training: run 200 synthetic (feature, target_rating) pairs
        through the net with SGD to make predictions fall in a realistic range.
        """
        rng = np.random.default_rng(7)
        lr = 0.01
        for _ in range(200):
            x = rng.random(3 + len(GENRE_VOCAB)).astype(np.float64)
            # Target: rating ≈ base_rating component  (simulate IMDb-like)
            target = x[1] * 0.8 + 0.1  # 0 to 1
            # Forward
            h1 = self._relu(x @ self.W1 + self.b1)
            h2 = self._relu(h1 @ self.W2 + self.b2)
            raw = h2 @ self.W3 + self.b3
            pred = self._sigmoid(raw)
            # MSE gradient
            delta3 = (pred - target) * pred * (1 - pred)
            dW3 = h2[:, None] * delta3[None, :]
            db3 = delta3
            delta2 = (delta3 @ self.W3.T) * (h2 > 0)
            dW2 = h1[:, None] * delta2[None, :]
            db2 = delta2
            delta1 = (delta2 @ self.W2.T) * (h1 > 0)
            dW1 = x[:, None] * delta1[None, :]
            db1 = delta1
            self.W1 -= lr * dW1; self.b1 -= lr * db1
            self.W2 -= lr * dW2; self.b2 -= lr * db2
            self.W3 -= lr * dW3; self.b3 -= lr * db3

    def predict(self, movies_df: pd.DataFrame) -> Dict[int, float]:
        """Return {movie_id: predicted_rating} dict."""
        results = {}
        for _, row in movies_df.iterrows():
            feat = _movie_features(row)
            raw = self._forward(feat)
            # Scale to realistic 5–9.5 range  
            pred_rating = round(5.0 + raw * 4.5, 2)
            results[row['id']] = pred_rating
        return results
