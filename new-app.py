import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Steam AI Recommender", layout="wide")

# -----------------------------
# 1 Load Dataset
# -----------------------------

@st.cache_data
def load_data():

    df = pd.read_csv(
        "base_games.csv",   # 改成你的dataset路径
        encoding="utf-8"
    )

    # 只保留需要的column
    df = df[[
        "name",
        "genres",
        "categories",
        "tags",
        "positive",
        "negative",
        "price",
        "short_description"
    ]]

    df.columns = [
        "Name",
        "Genres",
        "Categories",
        "Tags",
        "Positive",
        "Negative",
        "Price",
        "Description"
    ]

    df = df.dropna(subset=["Name","Genres"])

    df["Tags"] = df["Tags"].fillna("")
    df["Categories"] = df["Categories"].fillna("")
    df["Description"] = df["Description"].fillna("")

    df["Positive"] = pd.to_numeric(df["Positive"], errors="coerce")
    df["Negative"] = pd.to_numeric(df["Negative"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    df = df.dropna(subset=["Positive","Negative"])

    # -----------------------------
    # Review Score
    # -----------------------------

    df["total_reviews"] = df["Positive"] + df["Negative"]

    df = df[df["total_reviews"] > 20]

    df["rating_ratio"] = df["Positive"] / df["total_reviews"]

    df["popularity"] = np.log10(df["total_reviews"] + 1)

    # -----------------------------
    # Text Features
    # -----------------------------

    text_cols = ["Genres","Categories","Tags","Description"]

    df[text_cols] = df[text_cols].astype(str)

    df["combined_features"] = df[text_cols].agg(" ".join, axis=1)

    df = df.reset_index(drop=True)

    return df


df = load_data()

# -----------------------------
# 2 Train AI Model
# -----------------------------

@st.cache_resource
def train_model(data):

    tfidf = TfidfVectorizer(
        stop_words="english",
        max_features=15000,
        ngram_range=(1,2)
    )

    matrix = tfidf.fit_transform(data["combined_features"])

    return matrix


tfidf_matrix = train_model(df)

# -----------------------------
# 3 Recommendation Reason
# -----------------------------

def generate_reason(input_game, rec_game):

    reasons = []

    # genre overlap
    g1 = set(str(input_game["Genres"]).split(","))
    g2 = set(str(rec_game["Genres"]).split(","))

    common_genre = g1 & g2

    if common_genre:
        reasons.append(
            "Shares genres: " + ", ".join(list(common_genre)[:2])
        )

    # tag overlap
    t1 = set(str(input_game["Tags"]).split(","))
    t2 = set(str(rec_game["Tags"]).split(","))

    common_tags = t1 & t2

    if common_tags:
        reasons.append(
            "Similar tags: " + ", ".join(list(common_tags)[:3])
        )

    # review rating
    if rec_game["rating_ratio"] > 0.9:
        reasons.append("Very positive reviews")

    elif rec_game["rating_ratio"] > 0.8:
        reasons.append("Mostly positive reviews")

    # popularity
    if rec_game["total_reviews"] > 50000:
        reasons.append("Very popular on Steam")

    return reasons


# -----------------------------
# 4 Recommendation Algorithm
# -----------------------------

def recommend_game(title, top_n=6):

    matches = df[df["Name"].str.contains(title, case=False, na=False)]

    if matches.empty:
        return None

    idx = matches.index[0]

    cosine_sim = cosine_similarity(
        tfidf_matrix[idx],
        tfidf_matrix
    ).flatten()

    sim_indices = cosine_sim.argsort()[::-1]

    sim_indices = [i for i in sim_indices if i != idx]

    sim_indices = sim_indices[:100]

    candidates = df.iloc[sim_indices].copy()

    candidates["similarity"] = cosine_sim[sim_indices]

    # Hybrid Ranking
    candidates["hybrid_score"] = (
        candidates["similarity"] * 0.6 +
        candidates["rating_ratio"] * 0.2 +
        candidates["popularity"] * 0.2
    )

    candidates = candidates.sort_values(
        by="hybrid_score",
        ascending=False
    )

    candidates = candidates.drop_duplicates(subset="Name")

    results = candidates.head(top_n).copy()

    input_game = df.iloc[idx]

    reasons = []

    for _, row in results.iterrows():

        reasons.append(
            generate_reason(input_game, row)
        )

    results["reason"] = reasons

    return results


# -----------------------------
# 5 Popular Games
# -----------------------------

def get_popular_games():

    return df.sort_values(
        by="popularity",
        ascending=False
    ).head(6)


# -----------------------------
# 6 UI
# -----------------------------

st.title("🎮 Steam AI Game Recommender")

st.sidebar.success(f"Dataset Loaded: {len(df)} games")

search_query = st.text_input(
    "Search a game:",
    placeholder="Example: Elden Ring, Dota 2, Portal"
)

# -----------------------------
# Search
# -----------------------------

if search_query:

    results = recommend_game(search_query)

    if results is None:

        st.warning("Game not found")

    else:

        st.success("Recommended Games")

        cols = st.columns(3)

        for i, (_, row) in enumerate(results.iterrows()):

            with cols[i % 3]:

                st.subheader(row["Name"])

                st.caption(f"Genres: {row['Genres']}")

                st.write(f"💰 Price: ${row['Price']}")

                st.write(
                    f"⭐ Rating: {(row['rating_ratio']*100):.1f}%"
                )

                st.write(
                    f"🧾 Reviews: {int(row['total_reviews'])}"
                )

                if row["reason"]:

                    st.write("Why recommended:")

                    for r in row["reason"]:
                        st.caption("• " + r)

                st.divider()

# -----------------------------
# Popular Games
# -----------------------------

else:

    st.subheader("🔥 Popular Steam Games")

    popular = get_popular_games()

    cols = st.columns(3)

    for i, (_, row) in enumerate(popular.iterrows()):

        with cols[i % 3]:

            st.subheader(row["Name"])

            st.caption(row["Genres"])

            st.write(
                f"⭐ Rating: {(row['rating_ratio']*100):.1f}%"
            )

            st.write(
                f"🧾 Reviews: {int(row['total_reviews'])}"
            )

            st.divider()


# -----------------------------
# Footer
# -----------------------------

st.sidebar.markdown("---")

st.sidebar.write("AI Model")
st.sidebar.write("Content-Based Filtering")
st.sidebar.write("TF-IDF + Cosine Similarity")

st.sidebar.write("Ranking")
st.sidebar.write("Hybrid Score System")