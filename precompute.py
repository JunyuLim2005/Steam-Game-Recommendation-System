"""
precompute.py — Run this ONCE before launching the app.
Usage: python precompute.py

Builds all cache files so the Streamlit app loads instantly.
Progress is printed to terminal. Takes ~5–20 min depending on dataset size.
"""

import os
import json
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

# ── Config (must match steam_recommender.py) ────────────────────────────────────
CACHE_DIR       = "cache"
PARQUET_PATH    = os.path.join(CACHE_DIR, "games.parquet")
TFIDF_PATH      = os.path.join(CACHE_DIR, "tfidf_matrix.npz")
TOPK_TFIDF_PATH = os.path.join(CACHE_DIR, "top_k_tfidf.npz")
TOPK_HYB_PATH   = os.path.join(CACHE_DIR, "top_k_hybrid.npz")
CF_LATENT_PATH  = os.path.join(CACHE_DIR, "cf_latent.npy")
TOPK_CF_PATH    = os.path.join(CACHE_DIR, "top_k_cf.npz")
TOPK_POP_PATH   = os.path.join(CACHE_DIR, "top_k_popular.npz")
CONFIG_PATH     = os.path.join(CACHE_DIR, "config.json")
GAMES_JSON      = "games.json"

# ── All tuneable weights/params — the app reads these back from config.json ─────
MAX_FEATURES    = 5000
SVD_COMPONENTS  = 150
TOP_K_STORE     = 50
BATCH_SIZE      = 500

# Method 1 blending weights (must sum to 1.0)
TFIDF_WEIGHT    = 0.4
JACCARD_WEIGHT  = 0.6

# Method 3 blending weights (must sum to 1.0)
CONTENT_WEIGHT  = 0.5
POPULAR_WEIGHT  = 0.5
# ────────────────────────────────────────────────────────────────────────────────

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_tags(x):
    return {k: int(v) for k, v in x.items()} if isinstance(x, dict) else {}


def weighted_tag_string(td):
    parts = []
    for tag, score in td.items():
        parts.extend([tag.replace(" ", "_")] * max(1, score // 200))
    return " ".join(parts)


def tag_jaccard(a, b):
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    return sum(min(a.get(k,0), b.get(k,0)) for k in keys) / \
           sum(max(a.get(k,0), b.get(k,0)) for k in keys)


def build_content(df):
    return (
        (df["genres_str"]    + " ") * 3 +
        (df["tags_weighted"] + " ") * 2 +
        df["short_description"] + " " +
        df["about_the_game"]
    )


def precompute():
    os.makedirs(CACHE_DIR, exist_ok=True)
    total_start = time.time()

    # ── 1. Load & clean ──────────────────────────────────────────────────────────
    log("Loading games.json …")
    with open(GAMES_JSON, "r", encoding="utf8") as f:
        data = json.load(f)

    df = pd.DataFrame.from_dict(data, orient="index")
    df.reset_index(inplace=True)
    df.rename(columns={"index": "app_id"}, inplace=True)
    log(f"Raw records: {len(df):,}")

    df["tags_dict"] = df["tags"].apply(parse_tags)
    df["genres"]    = df["genres"].apply(lambda x: x if isinstance(x, list) else [])

    mask = (df["tags_dict"].apply(len) > 0) | (df["genres"].apply(len) > 0)
    df   = df[mask].copy()
    df.reset_index(drop=True, inplace=True)
    log(f"After filter: {len(df):,} games")

    for col in ["about_the_game", "short_description"]:
        df[col] = df[col].fillna("")
    df["name"]     = df["name"].fillna("Unknown")
    df["price"]    = pd.to_numeric(df["price"],    errors="coerce").fillna(0.0)
    df["positive"] = pd.to_numeric(df.get("positive", 0), errors="coerce").fillna(0).astype(int)
    df["negative"] = pd.to_numeric(df.get("negative", 0), errors="coerce").fillna(0).astype(int)
    df["peak_ccu"] = pd.to_numeric(df.get("peak_ccu", 0), errors="coerce").fillna(0).astype(int)

    df["tags_weighted"] = df["tags_dict"].apply(weighted_tag_string)
    df["genres_str"]    = df["genres"].apply(lambda x: " ".join(x))
    df["content"]       = build_content(df)

    slim = df[["app_id","name","price","genres_str","tags_weighted",
               "short_description","positive","negative","peak_ccu","content"]].copy()
    slim["tags_json"] = df["tags_dict"].apply(json.dumps)
    slim.to_parquet(PARQUET_PATH, index=False)
    log(f"✅ Saved {PARQUET_PATH}")

    # ── 2. TF-IDF ───────────────────────────────────────────────────────────────
    log("Building TF-IDF matrix …")
    tfidf        = TfidfVectorizer(stop_words="english", max_features=MAX_FEATURES)
    tfidf_matrix = tfidf.fit_transform(df["content"])
    sp.save_npz(TFIDF_PATH, tfidf_matrix)
    log(f"✅ Saved {TFIDF_PATH}  shape={tfidf_matrix.shape}")

    n           = tfidf_matrix.shape[0]
    CANDIDATE_K = min(200, n - 1)
    tags_list   = df["tags_dict"].tolist()

    # ── 3. Method 1 — Content-Based top-K ───────────────────────────────────────
    log(f"[Method 1] Computing content-based top-{TOP_K_STORE} (batches of {BATCH_SIZE}) …")
    m1_idx    = np.zeros((n, TOP_K_STORE), dtype=np.int32)
    m1_scores = np.zeros((n, TOP_K_STORE), dtype=np.float16)
    m1t_idx   = np.zeros((n, TOP_K_STORE), dtype=np.int32)
    m1t_scores= np.zeros((n, TOP_K_STORE), dtype=np.float16)

    t0 = time.time()
    for start in range(0, n, BATCH_SIZE):
        end  = min(start + BATCH_SIZE, n)
        sims = cosine_similarity(tfidf_matrix[start:end], tfidf_matrix)

        for li, gi in enumerate(range(start, end)):
            row     = sims[li].copy()
            row[gi] = -1
            cand    = np.argpartition(row, -CANDIDATE_K)[-CANDIDATE_K:]
            cs      = cand[np.argsort(row[cand])[::-1]]

            m1t_idx[gi]    = cs[:TOP_K_STORE]
            m1t_scores[gi] = row[cs[:TOP_K_STORE]].astype(np.float16)

            jac  = np.array([tag_jaccard(tags_list[gi], tags_list[j]) for j in cs], dtype=np.float32)
            hyb  = TFIDF_WEIGHT * row[cs].astype(np.float32) + JACCARD_WEIGHT * jac
            best = np.argsort(hyb)[::-1][:TOP_K_STORE]
            m1_idx[gi]    = cs[best]
            m1_scores[gi] = hyb[best].astype(np.float16)

        if (start // BATCH_SIZE) % 10 == 0:
            pct  = end / n * 100
            eta  = (time.time() - t0) / max(end, 1) * (n - end)
            log(f"  {pct:5.1f}%  ETA {eta/60:.1f} min")

    np.savez_compressed(TOPK_TFIDF_PATH, idx=m1t_idx, scores=m1t_scores)
    np.savez_compressed(TOPK_HYB_PATH,   idx=m1_idx,  scores=m1_scores)
    log(f"✅ Saved Method 1 caches  ({time.time()-t0:.0f}s)")

    # ── 4. Method 2 — Collaborative Filtering (SVD) ─────────────────────────────
    log(f"[Method 2] Building Game×Tag matrix …")
    all_tags = sorted({tag for td in tags_list for tag in td})
    tag2idx  = {t: i for i, t in enumerate(all_tags)}
    T        = len(all_tags)
    log(f"  {T:,} unique tags")

    rows_sp, cols_sp, vals_sp = [], [], []
    for gi, td in enumerate(tags_list):
        for tag, score in td.items():
            if tag in tag2idx:
                rows_sp.append(gi); cols_sp.append(tag2idx[tag]); vals_sp.append(float(score))

    game_tag = sp.csr_matrix((vals_sp, (rows_sp, cols_sp)), shape=(n, T), dtype=np.float32)

    log(f"  Running TruncatedSVD ({SVD_COMPONENTS} components) …")
    t0     = time.time()
    svd    = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=42)
    latent = normalize(svd.fit_transform(game_tag), norm="l2")
    np.save(CF_LATENT_PATH, latent)
    log(f"  SVD done in {time.time()-t0:.0f}s  explained variance: {svd.explained_variance_ratio_.sum():.3f}")

    log(f"  Computing CF top-{TOP_K_STORE} neighbours …")
    cf_idx    = np.zeros((n, TOP_K_STORE), dtype=np.int32)
    cf_scores = np.zeros((n, TOP_K_STORE), dtype=np.float16)
    t0 = time.time()

    for start in range(0, n, BATCH_SIZE):
        end   = min(start + BATCH_SIZE, n)
        sims  = latent[start:end] @ latent.T

        for li, gi in enumerate(range(start, end)):
            row     = sims[li].copy()
            row[gi] = -1
            best    = np.argpartition(row, -TOP_K_STORE)[-TOP_K_STORE:]
            best_s  = best[np.argsort(row[best])[::-1]]
            cf_idx[gi]    = best_s
            cf_scores[gi] = row[best_s].astype(np.float16)

        if (start // BATCH_SIZE) % 10 == 0:
            pct = end / n * 100
            eta = (time.time() - t0) / max(end, 1) * (n - end)
            log(f"  {pct:5.1f}%  ETA {eta/60:.1f} min")

    np.savez_compressed(TOPK_CF_PATH, idx=cf_idx, scores=cf_scores)
    log(f"✅ Saved Method 2 cache  ({time.time()-t0:.0f}s)")

    # ── 5. Method 3 — Popularity-Weighted Hybrid ─────────────────────────────────
    log("[Method 3] Computing popularity-weighted scores …")
    t0    = time.time()
    pos   = df["positive"].values.astype(float)
    neg   = df["negative"].values.astype(float)
    total = pos + neg
    ratio = np.where(total > 0, pos / total, 0.0)
    pop   = ratio * np.log1p(total) * np.log1p(df["peak_ccu"].values.astype(float))
    pop_norm = (pop - pop.min()) / (pop.max() - pop.min() + 1e-9)

    CANDIDATE_K_POP = min(300, n - 1)
    pop_idx    = np.zeros((n, TOP_K_STORE), dtype=np.int32)
    pop_scores = np.zeros((n, TOP_K_STORE), dtype=np.float16)

    for start in range(0, n, BATCH_SIZE):
        end  = min(start + BATCH_SIZE, n)
        sims = cosine_similarity(tfidf_matrix[start:end], tfidf_matrix)

        for li, gi in enumerate(range(start, end)):
            row     = sims[li].copy()
            row[gi] = -1
            cand    = np.argpartition(row, -CANDIDATE_K_POP)[-CANDIDATE_K_POP:]
            cs      = cand[np.argsort(row[cand])[::-1]]
            combined= CONTENT_WEIGHT * row[cs].astype(np.float32) + POPULAR_WEIGHT * pop_norm[cs].astype(np.float32)
            best    = np.argsort(combined)[::-1][:TOP_K_STORE]
            pop_idx[gi]    = cs[best]
            pop_scores[gi] = combined[best].astype(np.float16)

        if (start // BATCH_SIZE) % 10 == 0:
            pct = end / n * 100
            eta = (time.time() - t0) / max(end, 1) * (n - end)
            log(f"  {pct:5.1f}%  ETA {eta/60:.1f} min")

    np.savez_compressed(TOPK_POP_PATH, idx=pop_idx, scores=pop_scores)
    log(f"✅ Saved Method 3 cache  ({time.time()-t0:.0f}s)")

    # -- 6. Save config.json so the app reads real values, not hardcoded ones --
    config = {
        "tfidf_weight":   TFIDF_WEIGHT,
        "jaccard_weight": JACCARD_WEIGHT,
        "content_weight": CONTENT_WEIGHT,
        "popular_weight": POPULAR_WEIGHT,
        "svd_components": SVD_COMPONENTS,
        "top_k_store":    TOP_K_STORE,
        "max_features":   MAX_FEATURES,
    }
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
    log(f"✅ Saved {CONFIG_PATH}")

    log(f"\n🎉 All done! Total time: {(time.time()-total_start)/60:.1f} min")
    log("You can now run: streamlit run steam_recommender.py")


if __name__ == "__main__":
    precompute()