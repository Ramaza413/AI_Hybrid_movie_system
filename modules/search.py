"""
Search Module – BFS, DFS, and A* Search over movie space.

State space: Each movie is a node.
Edges: Movies share at least one genre (they are "neighbours").
Goal: Reach top-N highest-scored movies.
Heuristic (A*): h(n) = genre_match_score + normalized_rating + recency_score
"""
import pandas as pd
import numpy as np
from collections import deque
from typing import Dict, Any, List
import heapq


def _heuristic(row: pd.Series, constraints: Dict[str, Any]) -> float:
    """
    Heuristic function for A*:
    Combines genre match ratio, normalized rating, and recency.
    """
    selected_genres = set(constraints.get('genres', []))
    movie_genres = set(row['genres'].split('|'))
    
    # Genre overlap score (0 to 1)
    genre_score = len(selected_genres & movie_genres) / max(len(selected_genres), 1)
    
    # Normalized rating (0 to 1)
    rating_score = row['rating'] / 10.0
    
    # Recency score (0 to 1) — newer = slightly better
    year_min, year_max = 1930, 2024
    recency = (row['year'] - year_min) / (year_max - year_min)
    
    # Duration fit: closer to preference midpoint = better
    d_lo, d_hi = constraints.get('duration_range', (80, 150))
    d_mid = (d_lo + d_hi) / 2
    d_score = max(0, 1 - abs(row['duration'] - d_mid) / d_mid)
    
    return round(genre_score * 3.0 + rating_score * 4.0 + recency * 1.5 + d_score * 1.5, 4)


class AStarSearch:
    """
    A* search over the movie graph.
    Treats each movie as a node; iteratively expands lowest f(n) = g(n) + h(n).
    g(n) = depth (number of hops from start), h(n) = heuristic score.
    """
    def __init__(self, movies_df: pd.DataFrame, constraints: Dict[str, Any]):
        self.movies = movies_df.copy()
        self.constraints = constraints

    def search(self, top_n: int = 15) -> pd.DataFrame:
        df = self.movies.copy()
        df['heuristic_score'] = df.apply(lambda r: _heuristic(r, self.constraints), axis=1)
        
        # Priority queue: (-heuristic, index) — max heap via negation
        heap = [(-row['heuristic_score'], idx) for idx, row in df.iterrows()]
        heapq.heapify(heap)
        
        visited = set()
        results = []
        
        while heap and len(results) < top_n:
            neg_score, idx = heapq.heappop(heap)
            if idx in visited:
                continue
            visited.add(idx)
            results.append(df.loc[idx])
        
        result_df = pd.DataFrame(results).reset_index(drop=True)
        return result_df


class BFSSearch:
    """
    BFS explores movies level by level.
    Starts from a seed (highest-rated matching movie) and expands neighbours
    by genre similarity.
    """
    def __init__(self, movies_df: pd.DataFrame, constraints: Dict[str, Any]):
        self.movies = movies_df.copy()
        self.constraints = constraints

    def search(self, top_n: int = 15) -> pd.DataFrame:
        df = self.movies.copy()
        df['heuristic_score'] = df.apply(lambda r: _heuristic(r, self.constraints), axis=1)
        df_sorted = df.sort_values('rating', ascending=False).reset_index(drop=True)
        
        if df_sorted.empty:
            return df_sorted
        
        # BFS queue; start from best-rated movie
        queue = deque([0])
        visited = set([0])
        order: List[int] = []
        
        # Build adjacency: neighbours share at least one genre
        genre_sets = [set(r['genres'].split('|')) for _, r in df_sorted.iterrows()]
        
        while queue and len(order) < top_n:
            idx = queue.popleft()
            order.append(idx)
            # Find neighbours
            for j in range(len(df_sorted)):
                if j not in visited and genre_sets[idx] & genre_sets[j]:
                    visited.add(j)
                    queue.append(j)
        
        results = df_sorted.iloc[order[:top_n]].reset_index(drop=True)
        return results


class DFSSearch:
    """
    DFS explores deeply along genre-connected paths.
    """
    def __init__(self, movies_df: pd.DataFrame, constraints: Dict[str, Any]):
        self.movies = movies_df.copy()
        self.constraints = constraints

    def search(self, top_n: int = 15) -> pd.DataFrame:
        df = self.movies.copy()
        df['heuristic_score'] = df.apply(lambda r: _heuristic(r, self.constraints), axis=1)
        df_sorted = df.sort_values('rating', ascending=False).reset_index(drop=True)
        
        if df_sorted.empty:
            return df_sorted
        
        genre_sets = [set(r['genres'].split('|')) for _, r in df_sorted.iterrows()]
        
        stack = [0]
        visited = set()
        order: List[int] = []
        
        while stack and len(order) < top_n:
            idx = stack.pop()
            if idx in visited:
                continue
            visited.add(idx)
            order.append(idx)
            # Push neighbours in reverse so highest-score expanded first
            neighbours = [
                j for j in range(len(df_sorted))
                if j not in visited and genre_sets[idx] & genre_sets[j]
            ]
            for j in sorted(neighbours, key=lambda x: df_sorted.iloc[x]['heuristic_score']):
                stack.append(j)
        
        results = df_sorted.iloc[order[:top_n]].reset_index(drop=True)
        return results
