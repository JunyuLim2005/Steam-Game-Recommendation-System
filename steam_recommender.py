"""
Steam Game Recommender System — v9 (no hardcoded values)
Run with: streamlit run steam_recommender.py
Requires: pip install streamlit pandas scikit-learn scipy pyarrow rapidfuzz requests

Run precompute.py first to build cache files.

ALL tuneable values live in the CONFIG block below.
No magic numbers anywhere else in the code.
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import requests
from rapidfuzz import fuzz

# ════════════════════════════════════════════════════════════════════════════════
#  CONFIG — every tuneable value lives here, nowhere else
# ════════════════════════════════════════════════════════════════════════════════

# Paths
CACHE_DIR     = "cache"
PARQUET_PATH  = os.path.join(CACHE_DIR, "games.parquet")
TOPK_HYB_PATH = os.path.join(CACHE_DIR, "top_k_hybrid.npz")
TOPK_CF_PATH  = os.path.join(CACHE_DIR, "top_k_cf.npz")
TOPK_POP_PATH = os.path.join(CACHE_DIR, "top_k_popular.npz")
CONFIG_PATH   = os.path.join(CACHE_DIR, "config.json")   # written by precompute.py

# Fuzzy search
FUZZY_THRESHOLD    = 60    # 0–100; lower = more lenient matches
FUZZY_MAX_RESULTS  = 5     # max candidates shown in the dropdown

# Recommendation display
RECOMMEND_POOL_MULTIPLIER = 5    # pool = top_n × this (to allow dedup)
RECOMMEND_POOL_MIN        = 50   # floor for pool size
REASON_MAX_TAGS           = 4    # how many shared tags to show in "why recommended"

# Star rating
STAR_MAX = 5   # max stars (displayed as ⭐⭐⭐⭐⭐)

# Currency
SUPPORTED_CURRENCIES = ["USD", "MYR", "JPY", "CNY"]
CURRENCY_SYMBOLS     = {"USD": "$", "MYR": "RM", "JPY": "¥", "CNY": "¥"}
# JPY has no decimal places; all others use 2
NO_DECIMAL_CURRENCIES = {"JPY"}
# Live rate API (frankfurter.app, free, no key needed)
RATE_API_URL     = "https://api.frankfurter.app/latest?from=USD&to=MYR,JPY,CNY"
RATE_API_TIMEOUT = 4      # seconds
RATE_CACHE_TTL   = 3600   # seconds (1 hour)
# Fallback rates used only when API is unreachable
FALLBACK_RATES   = {"USD": 1.0, "MYR": 4.72, "JPY": 149.5, "CNY": 7.24}

# Required cache files the app refuses to start without
REQUIRED_CACHE = [PARQUET_PATH, TOPK_HYB_PATH, TOPK_CF_PATH, TOPK_POP_PATH]

# ════════════════════════════════════════════════════════════════════════════════
#  METHOD DEFINITIONS — weights/params read from config.json (written by precompute)
#  Fallback values used only if config.json is absent
# ════════════════════════════════════════════════════════════════════════════════

PRECOMPUTE_DEFAULTS = {
    "tfidf_weight":   0.4,
    "jaccard_weight": 0.6,
    "content_weight": 0.5,
    "popular_weight": 0.5,
    "svd_components": 150,
    "top_k_store":    50,
    "max_features":   5000,
}

# ════════════════════════════════════════════════════════════════════════════════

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

# ── Load precompute config (weights/params written by precompute.py) ────────────
@st.cache_data
def load_precompute_config() -> dict:
    """
    Reads config.json saved by precompute.py so the app always reflects
    the exact weights/params that were actually used to build the cache.
    Falls back to PRECOMPUTE_DEFAULTS if the file doesn't exist.
    """
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            cfg = json.load(f)
        # Fill any missing keys with defaults
        return {**PRECOMPUTE_DEFAULTS, **cfg}
    return PRECOMPUTE_DEFAULTS.copy()

cfg = load_precompute_config()

# ── Data loading ────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="⚡ Loading data …")
def load_all():
    df = pd.read_parquet(PARQUET_PATH, columns=[
        "name", "price", "genres_str", "positive", "negative", "tags_json"
    ])
    df["tags_dict"] = df["tags_json"].apply(json.loads)
    df.drop(columns=["tags_json"], inplace=True)

    hyb = np.load(TOPK_HYB_PATH, mmap_mode="r")
    cf  = np.load(TOPK_CF_PATH,  mmap_mode="r")
    pop = np.load(TOPK_POP_PATH, mmap_mode="r")

    indices = {
        "m1_hybrid":  (np.array(hyb["idx"]), np.array(hyb["scores"])),
        "m2_cf":      (np.array(cf["idx"]),  np.array(cf["scores"])),
        "m3_popular": (np.array(pop["idx"]), np.array(pop["scores"])),
    }
    return df, indices

df, indices = load_all()
game_names  = df["name"].tolist()
st.write(f"✅ **{len(df):,}** games loaded")

# ── Currency ────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=RATE_CACHE_TTL)
def fetch_rates() -> tuple[dict, bool]:
    """Fetch live rates from API; fall back to FALLBACK_RATES if unreachable."""
    try:
        r = requests.get(RATE_API_URL, timeout=RATE_API_TIMEOUT)
        if r.ok:
            rates = {"USD": 1.0}
            rates.update(r.json()["rates"])
            return rates, True
    except Exception:
        pass
    return FALLBACK_RATES, False


def convert_price(usd: float, rate: float, symbol: str, currency: str) -> str:
    if usd == 0:
        return "Free"
    v = usd * rate
    fmt = f"{v:.0f}" if currency in NO_DECIMAL_CURRENCIES else f"{v:.2f}"
    return f"{symbol}{fmt}"

# ── Fuzzy search ────────────────────────────────────────────────────────────────
def find_candidates(query: str, n: int = FUZZY_MAX_RESULTS) -> list[str]:
    q = query.strip().lower()
    if not q:
        return []

    prefix = [name for name in game_names if name.lower().startswith(q)]

    def score(name: str) -> float:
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
def make_reason(src_tags: dict, tgt_tags: dict, genres: str) -> str:
    shared = {
        t: min(src_tags.get(t, 0), tgt_tags.get(t, 0))
        for t in set(src_tags) & set(tgt_tags)
    }
    top = sorted(shared, key=shared.get, reverse=True)[:REASON_MAX_TAGS]
    if top:
        return "Shares: " + ", ".join(top)
    return ("Similar genre: " + genres) if genres else "Thematically similar"


def star_rating(pos: int, neg: int) -> str:
    total = pos + neg
    if total == 0:
        return "No reviews"
    ratio  = pos / total
    filled = round(ratio * STAR_MAX)
    empty  = STAR_MAX - filled
    return "⭐" * filled + "☆" * empty + f"  {ratio * 100:.0f}%"

# ── Recommend ───────────────────────────────────────────────────────────────────
def recommend(game_name: str, top_n: int, method: str,
              rate: float, symbol: str, currency: str) -> pd.DataFrame:
    src_idx  = df[df["name"] == game_name].index[0]
    src_tags = df.at[src_idx, "tags_dict"]

    idx_arr, scr_arr = indices[method]
    pool_size = min(idx_arr.shape[1], max(top_n * RECOMMEND_POOL_MULTIPLIER,
                                          RECOMMEND_POOL_MIN))
    n_idx = idx_arr[src_idx][:pool_size]
    n_scr = scr_arr[src_idx][:pool_size].astype(float)

    rows, seen_names = [], {game_name}
    for game_idx, match_score in zip(n_idx, n_scr):
        row      = df.iloc[int(game_idx)]
        rec_name = row["name"]
        if rec_name in seen_names:
            continue
        seen_names.add(rec_name)
        rows.append({
            "match_%":              round(float(match_score) * 100, 1),
            "name":                 rec_name,
            f"price ({currency})":  convert_price(float(row["price"]), rate, symbol, currency),
            "genres":               row["genres_str"],
            "why recommended":      make_reason(src_tags, row["tags_dict"], row["genres_str"]),
            "⭐ rating":            star_rating(int(row["positive"]), int(row["negative"])),
        })
        if len(rows) == top_n:
            break
    return pd.DataFrame(rows)

# ── Method info (built from cfg, not hardcoded strings) ─────────────────────────
def method_info(method: str) -> tuple[str, str]:
    tw  = cfg["tfidf_weight"]
    jw  = cfg["jaccard_weight"]
    cw  = cfg["content_weight"]
    pw  = cfg["popular_weight"]
    svd = cfg["svd_components"]
    k   = cfg["top_k_store"]
    mf  = cfg["max_features"]

    info = {
        "m1_hybrid": (
            "Content-Based Hybrid",
            f"Blends **TF-IDF text similarity** ({tw*100:.0f}%) with "
            f"**Weighted Tag Jaccard** ({jw*100:.0f}%). "
            f"TF-IDF vocabulary: {mf:,} features. "
            f"Prioritises community-validated tag consensus over raw text similarity. "
            f"Top-{k} neighbours precomputed.",
        ),
        "m2_cf": (
            "Collaborative Filtering (SVD)",
            f"Decomposes the Game×Tag vote matrix using **TruncatedSVD** "
            f"({svd} latent components) to find latent taste dimensions, "
            f"then retrieves the {k} nearest neighbours in latent space via cosine similarity. "
            f"Tag votes act as pseudo-user preferences.",
        ),
        "m3_popular": (
            "Popularity-Weighted Hybrid",
            f"Blends TF-IDF content similarity ({cw*100:.0f}%) with a "
            f"**popularity score** ({pw*100:.0f}%): "
            f"`review_ratio × log(total_reviews) × log(peak_ccu)`. "
            f"Biases results toward well-loved titles. Top-{k} neighbours precomputed.",
        ),
    }
    return info[method]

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
        currency = st.selectbox("💱 Currency", SUPPORTED_CURRENCIES)
    submitted = st.form_submit_button("🎮 Recommend Games", type="primary")

rates, live = fetch_rates()
rate   = rates.get(currency, FALLBACK_RATES.get(currency, 1.0))
symbol = CURRENCY_SYMBOLS[currency]
if currency != "USD":
    source = "live" if live else "offline fallback"
    st.caption(f"💱 1 USD = {rate:.4f} {currency}  ({source})")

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

title, desc = method_info(method)
st.info(f"**Method: {title}**\n\n{desc}")

st.divider()

# ── Search trigger ───────────────────────────────────────────────────────────────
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
    st.header("⚙️ Active config")
    st.json(cfg)

    st.divider()
    st.header("💱 Exchange rates")
    for cur in SUPPORTED_CURRENCIES:
        if cur != "USD":
            st.caption(f"1 USD = {rates.get(cur, FALLBACK_RATES.get(cur, '?')):.4f} {cur}")

    st.divider()
    st.header("📖 Column guide")
    st.markdown(f"""
**match_%** — similarity score (0–100)

**why recommended** — top {REASON_MAX_TAGS} shared tags ranked by vote strength

**⭐ rating** — `round(pos/(pos+neg) × {STAR_MAX})` stars from Steam reviews
    """)