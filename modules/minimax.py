"""
Minimax Module – Multi-user movie decision making.
User 1 = MAX player (wants to maximise their preference score).
User 2 = MIN player (models opposing preferences / compromise scenario).
Terminal states: movies that satisfy both users' minimum constraints.
"""
import pandas as pd
import numpy as np
from typing import Dict, Any


def _user_score(row: pd.Series, constraints: Dict[str, Any]) -> float:
    """Score a movie for a user based on genre overlap + rating."""
    selected = set(constraints.get('genres', []))
    movie_genres = set(row['genres'].split('|'))
    genre_match = len(selected & movie_genres) / max(len(selected), 1)
    rating_norm = row['rating'] / 10.0
    return genre_match * 5.0 + rating_norm * 5.0


class MinimaxDecision:
    """
    Applies Minimax to find movies that represent the best compromise.
    Strategy: select movies where max(min_score_u1, min_score_u2) is maximised.
    This finds Pareto-optimal compromises.
    """

    def __init__(self, movies_df: pd.DataFrame,
                 user1_constraints: Dict[str, Any],
                 user2_constraints: Dict[str, Any],
                 depth: int = 2):
        self.movies = movies_df.copy()
        self.u1 = user1_constraints
        self.u2 = user2_constraints
        self.depth = depth

    def _minimax(self, idx: int, depth: int, is_maximising: bool) -> float:
        row = self.movies.iloc[idx]
        if depth == 0:
            return _user_score(row, self.u1)
        
        if is_maximising:
            best = -np.inf
            for j in range(min(5, len(self.movies))):
                val = self._minimax(j, depth - 1, False)
                best = max(best, val)
            return best
        else:
            # MIN player prefers movies scoring high for them
            worst = np.inf
            for j in range(min(5, len(self.movies))):
                val = _user_score(self.movies.iloc[j], self.u2)
                worst = min(worst, val)
            return worst

    def resolve(self) -> pd.DataFrame:
        """Return movies sorted by compromise score."""
        scores = []
        for _, row in self.movies.iterrows():
            s1 = _user_score(row, self.u1)
            s2 = _user_score(row, self.u2)
            # Compromise = geometric mean of both scores
            compromise = (s1 * s2) ** 0.5
            scores.append(compromise)
        
        self.movies = self.movies.copy()
        self.movies['compromise_score'] = scores
        result = self.movies.sort_values('compromise_score', ascending=False)
        return result.reset_index(drop=True)
