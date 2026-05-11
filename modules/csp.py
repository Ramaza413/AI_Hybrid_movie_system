"""
CSP Module – Constraint Satisfaction Problem based filtering.
Each constraint is a hard constraint; all must be satisfied.
"""
import pandas as pd
from typing import Dict, Any


class CSPFilter:
    """
    Models movie filtering as a CSP.
    Variables    : Each movie is a candidate solution.
    Domain       : All movies in the dataset.
    Constraints  : Genre match, year range, duration range, min rating, language.
    Arc consistency is implicitly enforced by sequential constraint application.
    """

    def __init__(self, movies_df: pd.DataFrame):
        self.movies = movies_df.copy()

    def _constraint_genre(self, df: pd.DataFrame, genres: list) -> pd.DataFrame:
        """Movie must contain at least one selected genre."""
        if not genres:
            return df
        mask = df['genres'].apply(
            lambda g: any(sel in g.split('|') for sel in genres)
        )
        return df[mask]

    def _constraint_year(self, df: pd.DataFrame, year_range: tuple) -> pd.DataFrame:
        """Movie release year must be within range."""
        return df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

    def _constraint_duration(self, df: pd.DataFrame, duration_range: tuple) -> pd.DataFrame:
        """Movie duration must be within range."""
        return df[(df['duration'] >= duration_range[0]) & (df['duration'] <= duration_range[1])]

    def _constraint_rating(self, df: pd.DataFrame, min_rating: float) -> pd.DataFrame:
        """IMDb rating must be >= min_rating."""
        return df[df['rating'] >= min_rating]

    def _constraint_language(self, df: pd.DataFrame, language: str) -> pd.DataFrame:
        """Language filter (Any = no constraint)."""
        if language == "Any":
            return df
        return df[df['language'] == language]

    def apply(self, constraints: Dict[str, Any]) -> pd.DataFrame:
        """Apply all constraints and return valid movies."""
        df = self.movies.copy()
        df = self._constraint_genre(df, constraints.get('genres', []))
        df = self._constraint_year(df, constraints.get('year_range', (1900, 2030)))
        df = self._constraint_duration(df, constraints.get('duration_range', (0, 999)))
        df = self._constraint_rating(df, constraints.get('min_rating', 0.0))
        df = self._constraint_language(df, constraints.get('language', 'Any'))
        return df.reset_index(drop=True)
