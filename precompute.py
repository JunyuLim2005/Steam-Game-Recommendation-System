"""
precompute.py — Run this ONCE before launching the app.
Usage: python precompute.py

Builds all cache files so the Streamlit app loads instantly.
Progress is printed to terminal. Takes ~5–20 min depending on dataset size.

Methods computed:
  Method 1 — Content-Based Hybrid  (TF-IDF + Weighted Tag Jaccard)
  Method 2 — Collaborative Filtering  (TruncatedSVD on Game×Tag matrix)
  Method 3 — Popularity-Weighted Hybrid  (TF-IDF similarity + popularity score)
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")

# ── Config (must match steam_recommender.py) ────────────────────────────────────
CACHE_DIR       = "cache"
PARQUET_PATH    = os.path.join(CACHE_DIR, "games.parquet")
TFIDF_PATH      = os.path.join(CACHE_DIR, "tfidf_matrix.npz")
TOPK_HYB_PATH   = os.path.join(CACHE_DIR, "top_k_hybrid.npz")   # Method 1
CF_LATENT_PATH  = os.path.join(CACHE_DIR, "cf_latent.npy")
TOPK_CF_PATH    = os.path.join(CACHE_DIR, "top_k_cf.npz")        # Method 2
TOPK_POP_PATH   = os.path.join(CACHE_DIR, "top_k_popular.npz")   # Method 3
GAMES_JSON      = "games.json"

MAX_FEATURES    = 5000
SVD_COMPONENTS  = 150
TOP_K_STORE     = 50
BATCH_SIZE      = 500

EVAL_SAMPLE     = 500   # random query games used for evaluation
EVAL_TOP_N      = 5     # top-N list size used in evaluation
EVAL_SEED       = 42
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
    return sum(min(a.get(k, 0), b.get(k, 0)) for k in keys) / \
           sum(max(a.get(k, 0), b.get(k, 0)) for k in keys)


def build_content(df):
    return (
        (df["genres_str"]    + " ") * 3 +
        (df["tags_weighted"] + " ") * 2 +
        df["short_description"] + " " +
        df["about_the_game"]
    )


# ════════════════════════════════════════════════════════════════════════════════
# EVALUATION HELPERS
# ════════════════════════════════════════════════════════════════════════════════

def genre_consistency(query_genres_str, rec_genres_list):
    q_genres = set(query_genres_str.split())
    if not q_genres:
        return 0.0
    hits = sum(1 for g in rec_genres_list if q_genres & set(g.split()))
    return hits / len(rec_genres_list) if rec_genres_list else 0.0


def mean_tag_jaccard(query_tags, rec_tags_list):
    if not rec_tags_list:
        return 0.0
    return float(np.mean([tag_jaccard(query_tags, t) for t in rec_tags_list]))


def intra_list_diversity(rec_genres_list):
    n = len(rec_genres_list)
    if n < 2:
        return 0.0
    genre_sets = [set(g.split()) for g in rec_genres_list]
    diss = []
    for i in range(n):
        for j in range(i + 1, n):
            union = genre_sets[i] | genre_sets[j]
            inter = genre_sets[i] & genre_sets[j]
            sim   = len(inter) / len(union) if union else 0.0
            diss.append(1.0 - sim)
    return float(np.mean(diss))


def evaluate_method(method_name, idx_arr, scores_arr, df_eval,
                    tags_list_full, sample_indices):
    gc_scores, tj_scores, ild_scores, ms_scores = [], [], [], []
    seen_recs = set()

    for qi in sample_indices:
        pool     = min(idx_arr.shape[1], EVAL_TOP_N * 5)
        n_idx    = idx_arr[qi][:pool]
        n_scores = scores_arr[qi][:pool].astype(float)

        rec_rows = []
        seen_names = set()
        for ridx, sc in zip(n_idx, n_scores):
            name = df_eval.iloc[int(ridx)]["name"]
            if name in seen_names:
                continue
            seen_names.add(name)
            rec_rows.append((int(ridx), sc))
            if len(rec_rows) == EVAL_TOP_N:
                break

        if not rec_rows:
            continue

        rec_indices, rec_sc = zip(*rec_rows)
        q_genres = df_eval.iloc[qi]["genres_str"]
        r_genres = [df_eval.iloc[r]["genres_str"] for r in rec_indices]
        gc_scores.append(genre_consistency(q_genres, r_genres))
        tj_scores.append(mean_tag_jaccard(tags_list_full[qi],
                                          [tags_list_full[r] for r in rec_indices]))
        ild_scores.append(intra_list_diversity(r_genres))
        ms_scores.append(float(np.mean(rec_sc)) * 100)
        seen_recs.update(rec_indices)

    catalogue_cov = len(seen_recs) / len(df_eval) if len(df_eval) else 0.0
    return {
        "Method":                 method_name,
        "Genre Consistency (%)":  round(np.mean(gc_scores)  * 100, 1),
        "Mean Tag Jaccard":       round(np.mean(tj_scores),         3),
        "Intra-List Diversity":   round(np.mean(ild_scores),        3),
        "Mean Match Score (%)":   round(np.mean(ms_scores),         1),
        "Catalogue Coverage (%)": round(catalogue_cov        * 100, 1),
    }


def print_results_table(all_results):
    metrics = [k for k in all_results[0].keys() if k != "Method"]
    col_w   = max(len(m) for m in metrics) + 2
    mth_w   = max(len(r["Method"]) for r in all_results) + 2
    header  = f"{'Method':<{mth_w}}" + "".join(f"{m:>{col_w}}" for m in metrics)
    sep     = "=" * len(header)
    print(f"\n{sep}\n  EVALUATION RESULTS\n{sep}")
    print(header)
    print("-" * len(header))
    for r in all_results:
        print(f"{r['Method']:<{mth_w}}" +
              "".join(f"{str(r[m]):>{col_w}}" for m in metrics))
    print(sep + "\n")


def save_evaluation_charts(all_results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    methods  = [r["Method"] for r in all_results]
    metrics  = ["Genre Consistency (%)", "Mean Tag Jaccard",
                "Intra-List Diversity", "Mean Match Score (%)",
                "Catalogue Coverage (%)"]
    colours  = ["#4C72B0", "#C44E52", "#8172B2"]   # 3 methods now

    # Bar chart
    x     = np.arange(len(metrics))
    n_mth = len(methods)
    width = 0.22
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (res, col) in enumerate(zip(all_results, colours)):
        vals = [res[m] for m in metrics]
        bars = ax.bar(x + i * width - (n_mth - 1) * width / 2,
                      vals, width, label=res["Method"], color=col, alpha=0.88)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5, str(v),
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Genre\nConsistency (%)", "Mean Tag\nJaccard",
         "Intra-List\nDiversity", "Mean Match\nScore (%)",
         "Catalogue\nCoverage (%)"], fontsize=9)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("Evaluation Metrics by Recommendation Method",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    bar_path = os.path.join(out_dir, "eval_bar_chart.png")
    plt.savefig(bar_path, dpi=150)
    plt.close()
    log(f"✅ Saved bar chart → {bar_path}")

    # Radar chart
    norm_metrics = ["Genre Consistency (%)", "Mean Tag Jaccard",
                    "Intra-List Diversity", "Catalogue Coverage (%)"]
    all_vals = {m: [r[m] for r in all_results] for m in norm_metrics}
    maxv     = {m: max(v) if max(v) > 0 else 1 for m, v in all_vals.items()}
    angles   = np.linspace(0, 2 * np.pi, len(norm_metrics), endpoint=False).tolist()
    angles  += angles[:1]
    fig, ax  = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for res, col in zip(all_results, colours):
        vals = [res[m] / maxv[m] for m in norm_metrics] + \
               [res[norm_metrics[0]] / maxv[norm_metrics[0]]]
        ax.plot(angles, vals, "o-", linewidth=2, color=col, label=res["Method"])
        ax.fill(angles, vals, alpha=0.12, color=col)
    ax.set_thetagrids(np.degrees(angles[:-1]),
                      ["Genre\nConsistency", "Tag\nJaccard",
                       "Intra-List\nDiversity", "Catalogue\nCoverage"],
                      fontsize=9)
    ax.set_yticklabels([])
    ax.set_title("Method Shape Comparison (Normalised)",
                 fontsize=11, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    plt.tight_layout()
    radar_path = os.path.join(out_dir, "eval_radar_chart.png")
    plt.savefig(radar_path, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"✅ Saved radar chart → {radar_path}")


# ════════════════════════════════════════════════════════════════════════════════
# MAIN PRECOMPUTE
# ════════════════════════════════════════════════════════════════════════════════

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

    slim = df[["app_id", "name", "price", "genres_str", "tags_weighted",
               "short_description", "positive", "negative", "peak_ccu", "content"]].copy()
    slim["tags_json"] = df["tags_dict"].apply(json.dumps)
    slim.to_parquet(PARQUET_PATH, index=False)
    log(f"✅ Saved {PARQUET_PATH}")

    tags_list = df["tags_dict"].tolist()
    n         = len(df)

    # Fixed evaluation sample (reproducible)
    rng            = np.random.default_rng(EVAL_SEED)
    sample_indices = rng.choice(n, size=min(EVAL_SAMPLE, n), replace=False)
    log(f"Evaluation sample: {len(sample_indices):,} games (seed={EVAL_SEED})")

    # ── 2. TF-IDF matrix (shared by Method 1 and Method 3) ──────────────────────
    log("Building TF-IDF matrix …")
    tfidf        = TfidfVectorizer(stop_words="english", max_features=MAX_FEATURES)
    tfidf_matrix = tfidf.fit_transform(df["content"])
    sp.save_npz(TFIDF_PATH, tfidf_matrix)
    log(f"✅ Saved {TFIDF_PATH}  shape={tfidf_matrix.shape}")
    CANDIDATE_K = min(200, n - 1)

    # ── 3. Method 1 — Content-Based Hybrid (TF-IDF + Weighted Tag Jaccard) ───────
    log(f"[Method 1] Content-Based Hybrid — top-{TOP_K_STORE} (batches of {BATCH_SIZE}) …")
    m1_idx    = np.zeros((n, TOP_K_STORE), dtype=np.int32)
    m1_scores = np.zeros((n, TOP_K_STORE), dtype=np.float16)

    t0 = time.time()
    for start in range(0, n, BATCH_SIZE):
        end  = min(start + BATCH_SIZE, n)
        sims = cosine_similarity(tfidf_matrix[start:end], tfidf_matrix)

        for li, gi in enumerate(range(start, end)):
            row     = sims[li].copy()
            row[gi] = -1
            cand    = np.argpartition(row, -CANDIDATE_K)[-CANDIDATE_K:]
            cs      = cand[np.argsort(row[cand])[::-1]]

            # Weighted Jaccard similarity for each candidate
            jac  = np.array([tag_jaccard(tags_list[gi], tags_list[j])
                              for j in cs], dtype=np.float32)
            # Hybrid score: 40% TF-IDF cosine + 60% Tag Jaccard
            hyb  = 0.4 * row[cs].astype(np.float32) + 0.6 * jac
            best = np.argsort(hyb)[::-1][:TOP_K_STORE]
            m1_idx[gi]    = cs[best]
            m1_scores[gi] = hyb[best].astype(np.float16)

        if (start // BATCH_SIZE) % 10 == 0:
            pct = end / n * 100
            eta = (time.time() - t0) / max(end, 1) * (n - end)
            log(f"  {pct:5.1f}%  ETA {eta/60:.1f} min")

    np.savez_compressed(TOPK_HYB_PATH, idx=m1_idx, scores=m1_scores)
    log(f"✅ Saved Method 1 cache  ({time.time()-t0:.0f}s)")

    # Evaluate Method 1
    log("[Eval] Method 1 — Content-Based Hybrid …")
    res_m1 = evaluate_method("Content-Based Hybrid", m1_idx, m1_scores,
                              df, tags_list, sample_indices)
    for k, v in res_m1.items():
        if k != "Method":
            log(f"  {k}: {v}")

    # ── 4. Method 2 — Collaborative Filtering (TruncatedSVD) ────────────────────
    log(f"[Method 2] Collaborative Filtering — Building Game×Tag matrix …")
    all_tags = sorted({tag for td in tags_list for tag in td})
    tag2idx  = {t: i for i, t in enumerate(all_tags)}
    T        = len(all_tags)
    log(f"  {T:,} unique tags")

    rows_sp, cols_sp, vals_sp = [], [], []
    for gi, td in enumerate(tags_list):
        for tag, score in td.items():
            if tag in tag2idx:
                rows_sp.append(gi)
                cols_sp.append(tag2idx[tag])
                vals_sp.append(float(score))

    game_tag = sp.csr_matrix((vals_sp, (rows_sp, cols_sp)),
                              shape=(n, T), dtype=np.float32)

    log(f"  Running TruncatedSVD ({SVD_COMPONENTS} components) …")
    t0     = time.time()
    svd    = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=42)
    latent = normalize(svd.fit_transform(game_tag), norm="l2")
    np.save(CF_LATENT_PATH, latent)
    evr = svd.explained_variance_ratio_.sum()
    log(f"  SVD done in {time.time()-t0:.0f}s  explained variance: {evr:.3f}")

    log(f"  Computing CF top-{TOP_K_STORE} neighbours …")
    cf_idx    = np.zeros((n, TOP_K_STORE), dtype=np.int32)
    cf_scores = np.zeros((n, TOP_K_STORE), dtype=np.float16)
    t0 = time.time()

    for start in range(0, n, BATCH_SIZE):
        end  = min(start + BATCH_SIZE, n)
        sims = latent[start:end] @ latent.T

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

    # Evaluate Method 2
    log("[Eval] Method 2 — Collaborative Filtering …")
    res_m2 = evaluate_method("Collaborative Filtering", cf_idx, cf_scores,
                              df, tags_list, sample_indices)
    res_m2["SVD Explained Variance"] = round(float(evr), 3)
    for k, v in res_m2.items():
        if k != "Method":
            log(f"  {k}: {v}")

    # ── 5. Method 3 — Popularity-Weighted Hybrid ─────────────────────────────────
    log("[Method 3] Popularity-Weighted Hybrid …")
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
            row      = sims[li].copy()
            row[gi]  = -1
            cand     = np.argpartition(row, -CANDIDATE_K_POP)[-CANDIDATE_K_POP:]
            cs       = cand[np.argsort(row[cand])[::-1]]
            # Combined score: 50% TF-IDF cosine + 50% normalised popularity
            combined = 0.5 * row[cs].astype(np.float32) + \
                       0.5 * pop_norm[cs].astype(np.float32)
            best     = np.argsort(combined)[::-1][:TOP_K_STORE]
            pop_idx[gi]    = cs[best]
            pop_scores[gi] = combined[best].astype(np.float16)

        if (start // BATCH_SIZE) % 10 == 0:
            pct = end / n * 100
            eta = (time.time() - t0) / max(end, 1) * (n - end)
            log(f"  {pct:5.1f}%  ETA {eta/60:.1f} min")

    np.savez_compressed(TOPK_POP_PATH, idx=pop_idx, scores=pop_scores)
    log(f"✅ Saved Method 3 cache  ({time.time()-t0:.0f}s)")

    # Evaluate Method 3
    log("[Eval] Method 3 — Popularity-Weighted Hybrid …")
    res_m3 = evaluate_method("Popularity Hybrid", pop_idx, pop_scores,
                              df, tags_list, sample_indices)
    for k, v in res_m3.items():
        if k != "Method":
            log(f"  {k}: {v}")

    # ── 6. Combined evaluation summary ───────────────────────────────────────────
    all_results = [res_m1, res_m2, res_m3]
    print_results_table(all_results)

    csv_path = os.path.join(CACHE_DIR, "evaluation_results.csv")
    pd.DataFrame(all_results).to_csv(csv_path, index=False)
    log(f"✅ Saved evaluation table → {csv_path}")

    save_evaluation_charts(all_results, out_dir=CACHE_DIR)

    log(f"\n🎉 All done! Total time: {(time.time()-total_start)/60:.1f} min")
    log("You can now run: streamlit run steam_recommender.py")


if __name__ == "__main__":
    precompute()