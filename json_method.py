"""
Steam Game Recommender System — v6
Run with: streamlit run steam_recommender.py
Requires: pip install streamlit pandas scikit-learn scipy pyarrow rapidfuzz requests

WHAT CHANGED IN v6
──────────────────────────────────────────────────────────────────────
  - Currency selector: USD → MYR / JPY / CNY (live rates via API,
    falls back to hardcoded rates if offline)
  - Removed description column
  - Added "Why recommended" column: lists top shared tags between
    the query game and each result
  - Added "⭐ Rating" column: visual star score derived from
    positive/(positive+negative) review ratio
──────────────────────────────────────────────────────────────────────
"""

import os
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st
import requests
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Config ──────────────────────────────────────────────────────────────────────
CACHE_DIR       = "cache"
PARQUET_PATH    = os.path.join(CACHE_DIR, "games.parquet")
TFIDF_PATH      = os.path.join(CACHE_DIR, "tfidf_matrix.npz")
TOPK_TFIDF_PATH = os.path.join(CACHE_DIR, "top_k_tfidf.npz")
TOPK_HYB_PATH   = os.path.join(CACHE_DIR, "top_k_hybrid.npz")
GAMES_JSON      = "games.json"
MAX_FEATURES    = 5000
TOP_K_STORE     = 50
BATCH_SIZE      = 500
FUZZY_THRESHOLD = 60

# Fallback exchange rates (USD base) — used if live fetch fails
FALLBACK_RATES = {"USD": 1.0, "MYR": 4.72, "JPY": 149.5, "CNY": 7.24}
CURRENCY_SYMBOLS = {"USD": "$", "MYR": "RM", "JPY": "¥", "CNY": "¥"}
# ────────────────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Steam Game Recommender", layout="wide")
st.title("🎮 Steam Game Recommender System")

# ── Session state ───────────────────────────────────────────────────────────────
for key, default in {
    "search_triggered": False,
    "candidates":       [],
    "selected_game":    None,
    "last_input":       "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Currency helpers ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)   # refresh rates every hour
def fetch_rates() -> dict:
    """Fetch live USD exchange rates. Falls back to hardcoded if offline."""
    try:
        r = requests.get(
            "https://api.frankfurter.app/latest?from=USD&to=MYR,JPY,CNY",
            timeout=4,
        )
        if r.ok:
            data = r.json()
            rates = {"USD": 1.0}
            rates.update(data["rates"])   # {"MYR": ..., "JPY": ..., "CNY": ...}
            return rates
    except Exception:
        pass
    return FALLBACK_RATES


def convert_price(usd: float, rate: float, symbol: str, currency: str) -> str:
    if usd == 0:
        return "Free"
    converted = usd * rate
    # JPY: no decimal places; others: 2
    fmt = f"{converted:.0f}" if currency == "JPY" else f"{converted:.2f}"
    return f"{symbol}{fmt}"


# ── Feature helpers ─────────────────────────────────────────────────────────────

def parse_tags(x) -> dict:
    if isinstance(x, dict):
        return {k: int(v) for k, v in x.items()}
    return {}


def weighted_tag_string(tag_dict: dict) -> str:
    parts = []
    for tag, score in tag_dict.items():
        safe = tag.replace(" ", "_")
        parts.extend([safe] * max(1, score // 200))
    return " ".join(parts)


def build_content(df: pd.DataFrame) -> pd.Series:
    return (
        (df["genres_str"]    + " ") * 3
        + (df["tags_weighted"] + " ") * 2
        + df["short_description"] + " "
        + df["about_the_game"]
    )


def tag_jaccard(tags_a: dict, tags_b: dict) -> float:
    keys = set(tags_a) | set(tags_b)
    if not keys:
        return 0.0
    num = sum(min(tags_a.get(k, 0), tags_b.get(k, 0)) for k in keys)
    den = sum(max(tags_a.get(k, 0), tags_b.get(k, 0)) for k in keys)
    return num / den if den > 0 else 0.0


def find_candidates(user_input: str, game_names: list, n: int = 5) -> list:
    q = user_input.strip().lower()
    if not q:
        return []
    prefix_hits = [name for name in game_names if name.lower().startswith(q)]

    def score(name):
        return max(
            fuzz.token_set_ratio(q, name.lower()),
            fuzz.token_sort_ratio(q, name.lower()),
            fuzz.partial_ratio(q, name.lower()),
        )

    fuzzy_hits = [n for n in sorted(game_names, key=score, reverse=True)
                  if score(n) >= FUZZY_THRESHOLD]

    seen, result = set(), []
    for name in prefix_hits + fuzzy_hits:
        if name not in seen:
            seen.add(name)
            result.append(name)
        if len(result) == n:
            break
    return result


# ── Recommend reason ────────────────────────────────────────────────────────────

def make_reason(source_tags: dict, target_tags: dict, target_genres: str,
                match_pct: float) -> str:
    """
    Build a short human-readable reason for why this game was recommended.
    Shows the top shared tags (sorted by min score between the two games).
    """
    shared = {
        tag: min(source_tags.get(tag, 0), target_tags.get(tag, 0))
        for tag in set(source_tags) & set(target_tags)
    }
    top_tags = sorted(shared, key=shared.get, reverse=True)[:4]

    if top_tags:
        tag_str = ", ".join(top_tags)
        return f"Shares: {tag_str}"
    elif target_genres:
        return f"Similar genre: {target_genres}"
    else:
        return "Thematically similar"


def star_rating(positive: int, negative: int) -> str:
    """Convert review counts to a ⭐ display string + percentage."""
    total = positive + negative
    if total == 0:
        return "No reviews"
    ratio = positive / total
    stars = round(ratio * 5)
    bar   = "⭐" * stars + "☆" * (5 - stars)
    return f"{bar}  {ratio*100:.0f}%"


# ── Cache builders ──────────────────────────────────────────────────────────────

def build_cache():
    os.makedirs(CACHE_DIR, exist_ok=True)

    with st.spinner("📂 Loading games.json …"):
        with open(GAMES_JSON, "r", encoding="utf8") as f:
            data = json.load(f)

    df = pd.DataFrame.from_dict(data, orient="index")
    df.reset_index(inplace=True)
    df.rename(columns={"index": "app_id"}, inplace=True)

    with st.spinner("🧹 Cleaning dataset …"):
        df["tags_dict"] = df["tags"].apply(parse_tags)
        df["genres"]    = df["genres"].apply(lambda x: x if isinstance(x, list) else [])

        tag_mask   = df["tags_dict"].apply(len) > 0
        genre_mask = df["genres"].apply(len)    > 0
        df = df[tag_mask | genre_mask].copy()
        df.reset_index(drop=True, inplace=True)

        df["about_the_game"]    = df["about_the_game"].fillna("")
        df["short_description"] = df["short_description"].fillna("")
        df["name"]              = df["name"].fillna("Unknown")
        df["price"]             = pd.to_numeric(df["price"],    errors="coerce").fillna(0.0)
        df["positive"]          = pd.to_numeric(df.get("positive", 0), errors="coerce").fillna(0).astype(int)
        df["negative"]          = pd.to_numeric(df.get("negative", 0), errors="coerce").fillna(0).astype(int)

        df["tags_weighted"] = df["tags_dict"].apply(weighted_tag_string)
        df["genres_str"]    = df["genres"].apply(lambda x: " ".join(x))
        df["content"]       = build_content(df)

        slim = df[["app_id", "name", "price", "genres_str", "tags_weighted",
                   "short_description", "positive", "negative", "content"]].copy()
        slim["tags_json"] = df["tags_dict"].apply(json.dumps)
        slim.to_parquet(PARQUET_PATH, index=False)

    with st.spinner("🔢 Building TF-IDF matrix …"):
        tfidf        = TfidfVectorizer(stop_words="english", max_features=MAX_FEATURES)
        tfidf_matrix = tfidf.fit_transform(df["content"])
        sp.save_npz(TFIDF_PATH, tfidf_matrix)

    with st.spinner(f"⚡ Pre-computing top-{TOP_K_STORE} neighbours …"):
        n           = tfidf_matrix.shape[0]
        CANDIDATE_K = min(200, n - 1)

        tfidf_idx    = np.zeros((n, TOP_K_STORE), dtype=np.int32)
        tfidf_scores = np.zeros((n, TOP_K_STORE), dtype=np.float16)
        hyb_idx      = np.zeros((n, TOP_K_STORE), dtype=np.int32)
        hyb_scores   = np.zeros((n, TOP_K_STORE), dtype=np.float16)
        tags_list    = df["tags_dict"].tolist()
        progress     = st.progress(0)

        for start in range(0, n, BATCH_SIZE):
            end  = min(start + BATCH_SIZE, n)
            sims = cosine_similarity(tfidf_matrix[start:end], tfidf_matrix)

            for local_i, global_i in enumerate(range(start, end)):
                row           = sims[local_i].copy()
                row[global_i] = -1

                cand      = np.argpartition(row, -CANDIDATE_K)[-CANDIDATE_K:]
                cand_sort = cand[np.argsort(row[cand])[::-1]]

                tfidf_idx[global_i]    = cand_sort[:TOP_K_STORE]
                tfidf_scores[global_i] = row[cand_sort[:TOP_K_STORE]].astype(np.float16)

                jac_scores            = np.array(
                    [tag_jaccard(tags_list[global_i], tags_list[j]) for j in cand_sort],
                    dtype=np.float32,
                )
                hybrid                = 0.4 * row[cand_sort].astype(np.float32) + 0.6 * jac_scores
                best_hyb              = np.argsort(hybrid)[::-1][:TOP_K_STORE]
                hyb_idx[global_i]    = cand_sort[best_hyb]
                hyb_scores[global_i] = hybrid[best_hyb].astype(np.float16)

            progress.progress(end / n)

        np.savez_compressed(TOPK_TFIDF_PATH, idx=tfidf_idx, scores=tfidf_scores)
        np.savez_compressed(TOPK_HYB_PATH,   idx=hyb_idx,   scores=hyb_scores)
        progress.empty()

    st.success("✅ Cache built!")
    return df, tfidf_idx, tfidf_scores, hyb_idx, hyb_scores


def load_cache():
    df              = pd.read_parquet(PARQUET_PATH)
    df["tags_dict"] = df["tags_json"].apply(json.loads)
    t = np.load(TOPK_TFIDF_PATH)
    h = np.load(TOPK_HYB_PATH)
    return df, t["idx"], t["scores"], h["idx"], h["scores"]


@st.cache_resource(show_spinner=False)
def get_data():
    cache_ok = all(os.path.exists(p) for p in
                   [PARQUET_PATH, TFIDF_PATH, TOPK_TFIDF_PATH, TOPK_HYB_PATH])
    if cache_ok:
        with st.spinner("⚡ Loading from cache …"):
            return load_cache()
    return build_cache()


df, tfidf_idx, tfidf_scores, hyb_idx, hyb_scores = get_data()
game_names = df["name"].tolist()
st.write(f"✅ **{len(df):,}** games loaded")


# ── Recommend ───────────────────────────────────────────────────────────────────

def recommend(game_name: str, top_n: int, use_hybrid: bool,
              rate: float, symbol: str, currency: str) -> pd.DataFrame:
    src_idx = df[df["name"] == game_name].index[0]
    src_tags = df.at[src_idx, "tags_dict"]

    idx_arr = hyb_idx    if use_hybrid else tfidf_idx
    scr_arr = hyb_scores if use_hybrid else tfidf_scores

    n_idx = idx_arr[src_idx][:top_n]
    n_scr = scr_arr[src_idx][:top_n].astype(float)

    rows = []
    for i, (game_idx, match_score) in enumerate(zip(n_idx, n_scr)):
        row      = df.iloc[game_idx]
        tgt_tags = row["tags_dict"]
        reason   = make_reason(src_tags, tgt_tags, row["genres_str"], match_score)
        rating   = star_rating(int(row["positive"]), int(row["negative"]))
        price    = convert_price(float(row["price"]), rate, symbol, currency)

        rows.append({
            "match_%":       round(match_score * 100, 1),
            "name":          row["name"],
            "price":         price,
            "genres":        row["genres_str"],
            "why recommended": reason,
            "⭐ rating":     rating,
        })

    return pd.DataFrame(rows)


# ── UI ───────────────────────────────────────────────────────────────────────────

# Top controls
col1, col2, col3 = st.columns([3, 1, 1])
with col1:
    user_input = st.text_input("🔎 Enter a game name (partial names are OK)",
                               value=st.session_state["last_input"])
with col2:
    top_n = st.slider("Results", 3, 20, 5)
with col3:
    currency = st.selectbox("💱 Currency", ["USD", "MYR", "JPY", "CNY"])

# Fetch rates and show them
rates   = fetch_rates()
rate    = rates.get(currency, FALLBACK_RATES.get(currency, 1.0))
symbol  = CURRENCY_SYMBOLS[currency]

if currency != "USD":
    src = "live rate" if rates != FALLBACK_RATES else "offline fallback"
    st.caption(f"💱 1 USD = {rate:.4f} {currency}  ({src})")

# Scoring mode
mode = st.radio(
    "Scoring mode",
    ["🧬 Hybrid (TF-IDF + Tag Jaccard)  ← recommended",
     "📄 TF-IDF only (description similarity)"],
    horizontal=True,
)
use_hybrid = mode.startswith("🧬")

if use_hybrid:
    st.info("**Hybrid mode** blends description similarity (40%) with weighted tag overlap (60%). "
            "Great for genre-defined games like Souls-likes, Roguelikes, etc.", icon="🧬")
else:
    st.info("**TF-IDF only** compares game descriptions. "
            "May miss genre siblings that use different vocabulary.", icon="📄")

# Button row
btn_col1, btn_col2 = st.columns([2, 8])
with btn_col1:
    if st.button("🎮 Recommend Games", type="primary"):
        candidates = find_candidates(user_input, game_names)
        if not candidates:
            st.error("❌ No matching game found. Try a different spelling.")
            st.session_state["search_triggered"] = False
        else:
            st.session_state["search_triggered"] = True
            st.session_state["candidates"]       = candidates
            st.session_state["selected_game"]    = candidates[0]
            st.session_state["last_input"]        = user_input

with btn_col2:
    if st.session_state["search_triggered"]:
        if st.button("🔄 Search again"):
            st.session_state["search_triggered"] = False
            st.session_state["candidates"]       = []
            st.session_state["selected_game"]    = None
            st.session_state["last_input"]        = ""
            st.rerun()

# Results
if st.session_state["search_triggered"]:
    candidates = st.session_state["candidates"]

    if len(candidates) > 1:
        def _on_select():
            st.session_state["selected_game"] = st.session_state["_dropdown"]

        st.selectbox(
            "🤔 Did you mean one of these?",
            options=candidates,
            index=candidates.index(st.session_state["selected_game"])
                  if st.session_state["selected_game"] in candidates else 0,
            key="_dropdown",
            on_change=_on_select,
        )
        if st.session_state["selected_game"] not in candidates:
            st.session_state["selected_game"] = candidates[0]
    else:
        st.session_state["selected_game"] = candidates[0]

    selected = st.session_state["selected_game"]
    st.success(f"Recommendations for: **{selected}**")

    if st.checkbox("🔍 Show side-by-side comparison (Hybrid vs TF-IDF)"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**🧬 Hybrid**")
            st.dataframe(recommend(selected, top_n, True,  rate, symbol, currency),
                         use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**📄 TF-IDF only**")
            st.dataframe(recommend(selected, top_n, False, rate, symbol, currency),
                         use_container_width=True, hide_index=True)
    else:
        st.dataframe(
            recommend(selected, top_n, use_hybrid, rate, symbol, currency),
            use_container_width=True,
            hide_index=True,
        )

# Sidebar
with st.sidebar:
    st.header("⚙️ Cache")
    st.caption("Rebuild after updating games.json.")
    if st.button("🗑️ Clear cache & rebuild"):
        for p in [PARQUET_PATH, TFIDF_PATH, TOPK_TFIDF_PATH, TOPK_HYB_PATH]:
            if os.path.exists(p):
                os.remove(p)
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    st.header("💱 Exchange rates")
    for cur, r in rates.items():
        if cur != "USD":
            st.caption(f"1 USD = {r:.4f} {cur}")

    st.divider()
    st.header("📖 Column guide")
    st.markdown("""
**match_%** — hybrid similarity score (0–100)

**why recommended** — top tags shared between query game and result, sorted by strength of overlap

**⭐ rating** — star score from Steam reviews:
```
ratio = positive / (positive + negative)
stars = round(ratio × 5)
```
    """)