"""
Steam Game Recommender System — v9
Run with: streamlit run steam_recommender.py

IMPORTANT: Run precompute.py first:
  python precompute.py

Three recommendation methods:
  Method 1 — Content-Based Hybrid      (TF-IDF + Weighted Tag Jaccard)
  Method 2 — Collaborative Filtering   (TruncatedSVD on Game×Tag matrix)
  Method 3 — Popularity-Weighted Hybrid (TF-IDF similarity + popularity score)
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import requests
from rapidfuzz import fuzz

# ── Config ──────────────────────────────────────────────────────────────────────
CACHE_DIR    = "cache"
PARQUET_PATH = os.path.join(CACHE_DIR, "games.parquet")
TOPK_HYB_PATH= os.path.join(CACHE_DIR, "top_k_hybrid.npz")
TOPK_CF_PATH = os.path.join(CACHE_DIR, "top_k_cf.npz")
TOPK_POP_PATH= os.path.join(CACHE_DIR, "top_k_popular.npz")

FUZZY_THRESHOLD  = 60
FALLBACK_RATES   = {"USD": 1.0, "MYR": 4.72, "JPY": 149.5, "CNY": 7.24}
CURRENCY_SYMBOLS = {"USD": "$", "MYR": "RM", "JPY": "¥", "CNY": "¥"}

REQUIRED_CACHE = [PARQUET_PATH, TOPK_HYB_PATH, TOPK_CF_PATH, TOPK_POP_PATH]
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

# ── Cache check ─────────────────────────────────────────────────────────────────
missing = [p for p in REQUIRED_CACHE if not os.path.exists(p)]
if missing:
    st.error(
        "⚠️ Cache files not found. Please run **precompute.py** first:\n\n"
        "```\npython precompute.py\n```\n\n"
        f"Missing: {', '.join(os.path.basename(p) for p in missing)}"
    )
    st.stop()

# ── Data loading (once per server process) ──────────────────────────────────────
@st.cache_resource(show_spinner="⚡ Loading data …")
def load_all():
    df = pd.read_parquet(PARQUET_PATH, columns=[
        "name", "price", "genres_str", "positive", "negative", "tags_json"
    ])
    df["tags_dict"] = df["tags_json"].apply(json.loads)
    df.drop(columns=["tags_json"], inplace=True)

    hyb = np.load(TOPK_HYB_PATH,  mmap_mode="r")
    cf  = np.load(TOPK_CF_PATH,   mmap_mode="r")
    pop = np.load(TOPK_POP_PATH,  mmap_mode="r")

    indices = {
        "m1_hybrid":  (np.array(hyb["idx"]),  np.array(hyb["scores"])),
        "m2_cf":      (np.array(cf["idx"]),   np.array(cf["scores"])),
        "m3_popular": (np.array(pop["idx"]),  np.array(pop["scores"])),
    }
    return df, indices


df, indices = load_all()
game_names  = df["name"].tolist()
st.write(f"✅ **{len(df):,}** games loaded")


# ── Currency ────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def fetch_rates():
    try:
        r = requests.get(
            "https://api.frankfurter.app/latest?from=USD&to=MYR,JPY,CNY",
            timeout=4,
        )
        if r.ok:
            rates = {"USD": 1.0}
            rates.update(r.json()["rates"])
            return rates, True
    except Exception:
        pass
    return FALLBACK_RATES, False


def convert_price(usd, rate, symbol, currency):
    if usd == 0:
        return "Free"
    v = usd * rate
    return f"{symbol}{v:.0f}" if currency == "JPY" else f"{symbol}{v:.2f}"


# ── Fuzzy search ────────────────────────────────────────────────────────────────
def find_candidates(query, n=5):
    q = query.strip().lower()
    if not q:
        return []

    prefix = [name for name in game_names if name.lower().startswith(q)]

    def score(name):
        nl = name.lower()
        return max(
            fuzz.token_set_ratio(q, nl),
            fuzz.token_sort_ratio(q, nl),
            fuzz.partial_ratio(q, nl),
        )

    fuzzy = [nm for nm in sorted(game_names, key=score, reverse=True)
             if score(nm) >= FUZZY_THRESHOLD]

    seen, out = set(), []
    for name in prefix + fuzzy:
        if name not in seen:
            seen.add(name)
            out.append(name)
        if len(out) == n:
            break
    return out


# ── Display helpers ─────────────────────────────────────────────────────────────
def make_reason(src_tags, tgt_tags, genres):
    shared = {
        t: min(src_tags.get(t, 0), tgt_tags.get(t, 0))
        for t in set(src_tags) & set(tgt_tags)
    }
    top = sorted(shared, key=shared.get, reverse=True)[:4]
    if top:
        return "Shares: " + ", ".join(top)
    return ("Similar genre: " + genres) if genres else "Thematically similar"


def star_rating(pos, neg):
    total = pos + neg
    if total == 0:
        return "No reviews"
    ratio = pos / total
    stars = round(ratio * 5)
    return "⭐" * stars + "☆" * (5 - stars) + f"  {ratio*100:.0f}%"


# ── Recommend ───────────────────────────────────────────────────────────────────
def recommend(game_name, top_n, method, rate, symbol, currency):
    src_idx  = df[df["name"] == game_name].index[0]
    src_tags = df.at[src_idx, "tags_dict"]

    idx_arr, scr_arr = indices[method]

    # Pull a larger pool so deduplication by name still yields top_n results
    pool_size = min(idx_arr.shape[1], max(top_n * 5, 50))
    n_idx = idx_arr[src_idx][:pool_size]
    n_scr = scr_arr[src_idx][:pool_size].astype(float)

    rows = []
    seen_names = {game_name}

    for game_idx, match_score in zip(n_idx, n_scr):
        row      = df.iloc[int(game_idx)]
        rec_name = row["name"]

        if rec_name in seen_names:
            continue
        seen_names.add(rec_name)

        if rec_name == game_name:
            continue

        rows.append({
            "match_%":             round(float(match_score) * 100, 1),
            "name":                rec_name,
            f"price ({currency})": convert_price(float(row["price"]), rate, symbol, currency),
            "genres":              row["genres_str"],
            "why recommended":     make_reason(src_tags, row["tags_dict"], row["genres_str"]),
            "⭐ rating":           star_rating(int(row["positive"]), int(row["negative"])),
        })

        if len(rows) == top_n:
            break

    return pd.DataFrame(rows)


# ── UI ───────────────────────────────────────────────────────────────────────────
with st.form(key="search_form"):
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        user_input = st.text_input(
            "🔎 Enter a game name (partial names are OK)",
            value=st.session_state["last_input"],
        )
    with col2:
        top_n = st.slider("Results", 3, 20, 5)
    with col3:
        currency = st.selectbox("💱 Currency", ["USD", "MYR", "JPY", "CNY"])

    submitted = st.form_submit_button("🎮 Recommend Games", type="primary")

rates, live = fetch_rates()
rate   = rates.get(currency, 1.0)
symbol = CURRENCY_SYMBOLS[currency]
if currency != "USD":
    st.caption(f"💱 1 USD = {rate:.4f} {currency}  ({'live' if live else 'offline fallback'})")

st.divider()

# ── Method selector ─────────────────────────────────────────────────────────────
st.subheader("🧪 Recommendation Method")

METHOD_OPTIONS = {
    "🧬 Content-Based Hybrid  (TF-IDF + Tag Jaccard)":   "m1_hybrid",
    "🤝 Collaborative Filtering  (SVD on tag votes)":     "m2_cf",
    "🌟 Popularity-Weighted Hybrid  (similarity + fame)": "m3_popular",
}
method_label = st.radio(
    "method", list(METHOD_OPTIONS.keys()),
    horizontal=False, label_visibility="collapsed",
)
method = METHOD_OPTIONS[method_label]

METHOD_INFO = {
    "m1_hybrid":  (
        "Content-Based Hybrid",
        "Blends **TF-IDF text similarity** (40%) with **Weighted Tag Jaccard** (60%). "
        "Prioritises community-validated tag consensus over raw text similarity.",
        "✅ Highest genre consistency (95.8%)  ✅ Best tag overlap (0.316)  "
        "⚠️ Lower match score due to tag sparsity"
    ),
    "m2_cf":      (
        "Collaborative Filtering (SVD)",
        "Decomposes the Game×Tag vote matrix using **TruncatedSVD** (150 components) "
        "to find latent taste dimensions, then retrieves nearest neighbours in latent space.",
        "✅ Highest match score (60.3%)  ✅ Cross-genre discoveries  "
        "⚠️ Needs rich tag data"
    ),
    "m3_popular": (
        "Popularity-Weighted Hybrid",
        "Blends TF-IDF content similarity (50%) with a **popularity score** (50%): "
        "`review_ratio × log(reviews) × log(peak CCU)`.",
        "✅ Highest diversity (0.533)  ✅ Crowd-validated picks  "
        "⚠️ Biases toward blockbusters (Tag Jaccard: 0.085)"
    ),
}
title, desc, pros = METHOD_INFO[method]
st.info(f"**Method: {title}**\n\n{desc}\n\n_{pros}_")

st.divider()

# ── Handle form submission ───────────────────────────────────────────────────────
if submitted:
    candidates = find_candidates(user_input)
    if not candidates:
        st.error("❌ No matching game found. Try a different spelling.")
        st.session_state["search_triggered"] = False
    else:
        st.session_state.update({
            "search_triggered": True,
            "candidates":       candidates,
            "selected_game":    candidates[0],
            "last_input":       user_input,
        })

# ── Search again button ──────────────────────────────────────────────────────────
if st.session_state["search_triggered"]:
    if st.button("🔄 Search again"):
        st.session_state.update({
            "search_triggered": False,
            "candidates":       [],
            "selected_game":    None,
            "last_input":       "",
        })
        st.rerun()

# ── Results ─────────────────────────────────────────────────────────────────────
if st.session_state["search_triggered"]:
    candidates = st.session_state["candidates"]

    if len(candidates) > 1:
        def _on_select():
            st.session_state["selected_game"] = st.session_state["_dd"]

        st.selectbox(
            "🤔 Did you mean one of these?", candidates,
            index=candidates.index(st.session_state["selected_game"])
                  if st.session_state["selected_game"] in candidates else 0,
            key="_dd", on_change=_on_select,
        )
        if st.session_state["selected_game"] not in candidates:
            st.session_state["selected_game"] = candidates[0]
    else:
        st.session_state["selected_game"] = candidates[0]

    selected = st.session_state["selected_game"]
    st.success(f"Recommendations for: **{selected}**  |  {method_label.split('(')[0].strip()}")

    if st.checkbox("🔬 Compare all 3 methods side-by-side"):
        c1, c2, c3 = st.columns(3)
        for col, lbl, mth in [
            (c1, "🧬 Content-Based Hybrid",      "m1_hybrid"),
            (c2, "🤝 Collaborative Filtering",    "m2_cf"),
            (c3, "🌟 Popularity-Weighted Hybrid", "m3_popular"),
        ]:
            with col:
                st.markdown(f"**{lbl}**")
                st.dataframe(recommend(selected, top_n, mth, rate, symbol, currency),
                             use_container_width=True, hide_index=True)
    else:
        st.dataframe(
            recommend(selected, top_n, method, rate, symbol, currency),
            use_container_width=True, hide_index=True,
        )

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Info")
    st.markdown("""
**To rebuild cache** (after updating games.json):
```
python precompute.py
```
Then restart the Streamlit app.
    """)

    st.divider()
    st.header("💱 Exchange rates")
    for cur, r in rates.items():
        if cur != "USD":
            st.caption(f"1 USD = {r:.4f} {cur}")

    st.divider()
    st.header("📖 Column guide")
    st.markdown("""
**match_%** — similarity score (0–100)

**why recommended** — top shared tags ranked by vote strength

**⭐ rating** — `round(pos/(pos+neg) × 5)` stars
    """)

    st.divider()
    st.header("📊 Method results")
    st.markdown("""
| Method | Genre (%) | Tag Jaccard | Diversity | Match (%) |
|--------|-----------|-------------|-----------|-----------|
| M1 Hybrid | **95.8** | **0.316** | 0.401 | 33.8 |
| M2 CF | 91.7 | 0.288 | 0.415 | **60.3** |
| M3 Popular | 91.6 | 0.085 | **0.533** | 29.1 |

*Evaluated on 500-game random sample, top-5 lists*
    """)