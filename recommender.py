import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("steam_games.csv")

df["content"] = df["genres"] + " " + df["tags"]

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["content"])

similarity = cosine_similarity(tfidf_matrix)


def generate_reason(input_game, rec_game):

    reasons = []

    input_genres = set(input_game["genres"].split(";"))
    rec_genres = set(rec_game["genres"].split(";"))

    common_genres = input_genres & rec_genres

    if common_genres:
        reasons.append("Shares genres: " + ", ".join(common_genres))

    input_tags = set(input_game["tags"].split(";"))
    rec_tags = set(rec_game["tags"].split(";"))

    common_tags = input_tags & rec_tags

    if common_tags:
        reasons.append("Similar tags: " + ", ".join(list(common_tags)[:3]))

    if rec_game["score"] > 4.5:
        reasons.append("Highly rated by players")

    return reasons


def recommend(game_name, top_n=5):

    if game_name not in df["name"].values:
        return []

    idx = df[df["name"] == game_name].index[0]

    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    results = []

    for i in scores[1:top_n+1]:

        rec_game = df.iloc[i[0]]
        input_game = df.iloc[idx]

        reason = generate_reason(input_game, rec_game)

        results.append({
            "name": rec_game["name"],
            "genres": rec_game["genres"],
            "price": rec_game["price"],
            "score": rec_game["score"],
            "reason": reason
        })

    return results