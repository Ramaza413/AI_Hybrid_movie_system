"""
Hybrid AI Movie Recommendation & Decision System

"""

import streamlit as st
import pandas as pd
import numpy as np
from modules.dataset import load_dataset
from modules.csp import CSPFilter
from modules.search import AStarSearch, BFSSearch, DFSSearch
from modules.ml import KMeansClusterer, ANNPredictor
from modules.minimax import MinimaxDecision
from modules.explainer import generate_explanation

#Page Config 
st.set_page_config(
    page_title="MovieAI – Hybrid Movie Recommender",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Inter:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    background-color: #020c1b;
    color: #ccd6f6;
}
h1, h2, h3 { font-family: 'Orbitron', sans-serif; letter-spacing: 2px; }
.stApp { background: linear-gradient(135deg, #020c1b 0%, #0a192f 100%); }

/* ── Sidebar sliders & widgets ── */
[data-testid="stSidebar"] { background-color: #0a192f !important; }
[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[role="slider"] {
    background-color: #00b4d8 !important;
    border-color: #00b4d8 !important;
}
[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[data-testid="stThumbValue"] {
    color: #00b4d8 !important;
}
[data-testid="stSidebar"] .stSlider > div > div > div > div {
# ─── Custom CSS ────────────────────────────────────────────────────
    background: #00b4d8 !important;
}
.stSlider [aria-valuemin] { accent-color: #00b4d8 !important; }

/* ── Primary button ── */
.stButton > button[kind="primary"] {
    background-color: #00b4d8 !important;
    color: #020c1b !important;
    border: none !important;
    font-family: 'Orbitron', sans-serif !important;
    letter-spacing: 2px !important;
    font-weight: 700 !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #0096c7 !important;
    color: #ffffff !important;
}

/* ── Multiselect tags ── */
[data-baseweb="tag"] {
    background-color: #00b4d8 !important;
    color: #020c1b !important;
}

/* ── Checkbox ── */
[data-testid="stCheckbox"] input:checked + div {
    background-color: #00b4d8 !important;
    border-color: #00b4d8 !important;
}

div[data-testid="stMarkdownContainer"] .movie-card {
    background: linear-gradient(135deg, #0a192f 0%, #112240 100%) !important;
    border: 1px solid #00b4d8 !important;
    border-radius: 12px !important;
    padding: 18px !important;
    margin: 10px 0 !important;
    box-shadow: 0 4px 20px rgba(0,180,216,0.15) !important;
    display: block !important;
}
div[data-testid="stMarkdownContainer"] .movie-card h4 {
    color: #00b4d8 !important;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 1.1em !important;
    margin: 0 0 6px 0 !important;
}
div[data-testid="stMarkdownContainer"] .badge {
    display: inline-block !important;
    background: #00b4d8 !important;
    color: #020c1b !important;
    border-radius: 20px !important;
    padding: 2px 10px !important;
    font-size: 0.75em !important;
    margin: 2px !important;
    font-weight: 700 !important;
}
div[data-testid="stMarkdownContainer"] .badge-blue {
    background: #112240 !important;
    color: #90e0ef !important;
    border: 1px solid #00b4d8 !important;
}
div[data-testid="stMarkdownContainer"] .score-bar {
    height: 8px !important;
    border-radius: 4px !important;
    background: linear-gradient(90deg, #00b4d8, #90e0ef) !important;
    margin: 6px 0 !important;
    display: block !important;
}
div[data-testid="stMarkdownContainer"] .step-box {
    background: #0a192f !important;
    border-left: 4px solid #00b4d8 !important;
    padding: 10px 14px !important;
    border-radius: 0 8px 8px 0 !important;
    margin: 6px 0 !important;
    font-size: 0.9em !important;
    color: #ccd6f6 !important;
    display: block !important;
}
div[data-testid="stMarkdownContainer"] .metric-box {
    background: #0a192f !important;
    border: 1px solid #00b4d8 !important;
    border-radius: 10px !important;
    padding: 14px !important;
    text-align: center !important;
    display: block !important;
}
div[data-testid="stMarkdownContainer"] .metric-box .val {
    font-size: 2em !important;
    font-family: 'Orbitron', sans-serif !important;
    color: #00b4d8 !important;
    display: block !important;
}
div[data-testid="stMarkdownContainer"] .metric-box .lbl {
    font-size: 0.8em !important;
    color: #90e0ef !important;
    display: block !important;
}
</style>
""", unsafe_allow_html=True)

#  Header
st.markdown("""
<div style='text-align:center; padding: 20px 0 10px 0;'>
  <h1 style='font-size:3em; margin:0; color:#00b4d8;'>MOVIE AI</h1>
  <p style='color:#90e0ef; font-size:1em; margin:0;'>Hybrid AI Movie Recommendation & Decision System</p>
</div>
""", unsafe_allow_html=True)
st.divider()

# Load Dataset 
@st.cache_data
def get_data():
    return load_dataset()

movies_df = get_data()

# Sidebar: User Preferences
with st.sidebar:
    st.markdown("## YOUR PREFERENCES")
    st.caption("Fill in what you're in the mood for")

    genres = sorted(list(set(g for gs in movies_df['genres'].str.split('|') for g in gs)))
    selected_genres = st.multiselect("Genres", genres, default=["Action", "Drama"])

    min_year, max_year = int(movies_df['year'].min()), int(movies_df['year'].max())
    year_range = st.slider("Release Year", min_year, max_year, (2000, 2024))

    duration_range = st.slider("Duration (minutes)", 60, 240, (80, 150))

    min_rating = st.slider("Minimum Rating", 1.0, 10.0, 6.5, 0.5)

    language = st.selectbox("Language", ["Any", "English", "Korean", "Japanese"])

    search_algo = st.selectbox(" Search Algorithm", ["A* Search", "BFS", "DFS"])

    top_n = st.slider("Number of Recommendations", 3, 10, 5)

    st.divider()
    st.markdown("## Multi-User Mode (Minimax)")
    multi_user = st.checkbox("Enable multi-user decision")
    user2_genres = []
    if multi_user:
        st.caption("User 2 preferences:")
        user2_genres = st.multiselect("User 2 Genres", genres, default=["Comedy", "Romance"])
        user2_rating = st.slider("User 2 Min Rating", 1.0, 10.0, 7.0, 0.5)

    run_btn = st.button("GET RECOMMENDATIONS", use_container_width=True, type="primary")

# Main Content 
if not run_btn:
    # Welcome screen
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""<div class='metric-box'>
            <div class='val'>6</div><div class='lbl'>AI Techniques Used</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class='metric-box'>
            <div class='val'>{len(movies_df)}</div><div class='lbl'>Movies in Dataset</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class='metric-box'>
            <div class='val'>100%</div><div class='lbl'>Explainable AI</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("### AI Techniques in System")
    techs = [
        ("BFS / DFS", "Basic graph-based exploration of movie space"),
        ("A* Search", "Optimal path finding using heuristic cost function"),
        ("CSP", "Constraint satisfaction to filter movies by user rules"),
        ("K-Means", "Clusters movies into groups by feature similarity"),
        ("ANN", "Neural network predicts your rating for each movie"),
        ("Minimax", "Resolves multi-user preference conflicts optimally"),
    ]
    cols = st.columns(3)
    for i, (name, desc) in enumerate(techs):
        with cols[i % 3]:
            st.markdown(f"**{name}**\n\n{desc}")
    
    st.info(" Set your preferences in the sidebar and click **GET RECOMMENDATIONS**")

else:
    # Step 1: CSP Filtering
    st.markdown("## CSP Filter")
    constraints = {
        'genres': selected_genres,
        'year_range': year_range,
        'duration_range': duration_range,
        'min_rating': min_rating,
        'language': language,
    }

    csp = CSPFilter(movies_df)
    filtered_df = csp.apply(constraints)

    lang_text = f"lang = {language}" if language != 'Any' else ''

    st.markdown(f"""<div class='step-box'>
    CSP filtered <b>{len(movies_df)}</b> movies → <b>{len(filtered_df)}</b> movies satisfy all constraints.<br>
    Constraints applied: genres ∈ {selected_genres}, year ∈ {year_range}, 
    duration ∈ {duration_range}, rating ≥ {min_rating} {lang_text}
    </div>""", unsafe_allow_html=True)

    if len(filtered_df) == 0:
        st.error("No movies match your constraints. Try relaxing some filters.")
        st.stop()

    # Search Algorithm
    st.markdown("## Search Algorithms")
    if search_algo == "A* Search":
        searcher = AStarSearch(filtered_df, constraints)
    elif search_algo == "BFS":
        searcher = BFSSearch(filtered_df, constraints)
    else:
        searcher = DFSSearch(filtered_df, constraints)

    search_results = searcher.search(top_n=min(top_n * 3, len(filtered_df)))

    st.markdown(f"""<div class='step-box'>
    <b>{search_algo}</b> explored the filtered movie space and returned 
    <b>{len(search_results)}</b> candidate movies ranked by heuristic score 
    (genre match + rating + recency).
    </div>""", unsafe_allow_html=True)
    #  K-Means Clustering 
    st.markdown("## K-mean Clustering")
    kmeans = KMeansClusterer(filtered_df)
    cluster_labels, user_cluster = kmeans.fit_predict(constraints)
    st.markdown(f"""<div class='step-box'>
            K-Means (k=5) clustered movies by features (year, rating, duration, genre encoding).
            Your preference profile maps to <b>Cluster #{user_cluster}</b>. 
            Movies in your cluster are prioritized.
        </div>""", unsafe_allow_html=True)

        # Show cluster distribution
    cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
    st.bar_chart(cluster_counts.rename("Movies in Cluster"))

    # ANN Rating Prediction
    st.markdown("## ANN Prediction")
    ann = ANNPredictor()
    predicted_ratings = ann.predict(search_results)
    st.markdown(f"""<div class='step-box'>
            Artificial Neural Network (3-layer: 16→8→1) trained on movie features 
            to predict your personal rating. Top predicted score: 
            <b>{max(predicted_ratings.values()):.2f}/10</b>
        </div>""", unsafe_allow_html=True)

    #  Minimax 
    final_results = search_results
    if multi_user and user2_genres:
        st.markdown("## MiniMAX")
        u2_constraints = {'genres': user2_genres, 'min_rating': user2_rating}
        mm = MinimaxDecision(search_results, constraints, u2_constraints)
        final_results = mm.resolve()
        st.markdown(f"""<div class='step-box'>
                Minimax treated User 1 as MAX player and User 2 as MIN player. 
                Found <b>{len(final_results)}</b> movies that represent optimal compromise 
                between both users' preferences.
            </div>""", unsafe_allow_html=True)

    # Recommendations 
    st.markdown("## TOP RECOMMENDATIONS")

    # Combine scores: search heuristic + ANN prediction + cluster bonus
    scored = []
    for _, row in final_results.iterrows():
        mid = row['id']
        ann_score = predicted_ratings.get(mid, 5.0)
        cluster_bonus = 1.0 if cluster_labels[filtered_df.index.get_loc(
            filtered_df[filtered_df['id'] == mid].index[0]
        )] == user_cluster else 0.0
        heuristic = row.get('heuristic_score', 5.0)
        final_score = (ann_score * 0.4 + heuristic * 0.4 + cluster_bonus * 2.0)
        scored.append((final_score, row, ann_score))

    scored.sort(key=lambda x: -x[0])
    top_movies = scored[:top_n]

    for rank, (score, movie, ann_score) in enumerate(top_movies, 1):
        genre_badges = "".join([f"<span class='badge'>{g}</span>" for g in movie['genres'].split('|')[:3]])
        explanation = generate_explanation(movie, constraints, ann_score, rank)
        bar_width = int(score / (scored[0][0] + 0.001) * 100)

        st.markdown(f"""
        <div class='movie-card'>
            <h4>#{rank} &nbsp; {movie['title']} ({int(movie['year'])})</h4>
            {genre_badges}
            <span class='badge badge-blue'>{int(movie['duration'])} min</span>
            <span class='badge badge-blue'>{movie['language']}</span>
            <div style='margin:8px 0 2px 0; color:#8888aa; font-size:0.85em;'>AI Score</div>
            <div class='score-bar' style='width:{bar_width}%;'></div>
            <div style='display:flex; gap:20px; margin:8px 0; font-size:0.9em;'>
                <span>IMDb: <b>{movie['rating']:.1f}</b></span>
                <span>ANN Predicted: <b>{ann_score:.1f}</b></span>
                <span>Final Score: <b>{score:.2f}</b></span>
            </div>
            <div style='color:#aaaacc; font-size:0.85em; margin-top:8px; border-top:1px solid #533483; padding-top:8px;'>
                 <i>{explanation}</i>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Summary Table
    st.markdown("## Summary Table")
    table_data = []
    for rank, (score, movie, ann_score) in enumerate(top_movies, 1):
        table_data.append({
            "Rank": rank,
            "Title": movie['title'],
            "Year": int(movie['year']),
            "Genre": movie['genres'].replace("|", ", "),
            "IMDb": f"{movie['rating']:.1f}",
            "ANN Predicted": f"{ann_score:.1f}",
            "AI Score": f"{score:.2f}",
        })
    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)