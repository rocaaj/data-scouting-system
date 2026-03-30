"""
scripts/04_clustering.py
=========================
Clusters players using KMeans on scaled per-90 performance features.

REFACTORED: Three independent KMeans models — one per outfield position group
(DF, MF, FW) — plus a separate GK model. The previous implementation fit a
single model across all outfield positions, which blended archetypes:
a defender's near-zero gls_p90 distorted attacker cluster centroids and vice
versa. Separate models ensure each cluster is a pure within-position archetype.

Steps:
  1. Load data/processed/clustering_features.csv
  2. Split into four subsets: DF, MF, FW, GK
  3. For each subset independently:
     a. Run elbow / silhouette / Davies-Bouldin diagnostics (K 2–12)
     b. Choose optimal K with a position-specific minimum floor
     c. Fit final KMeans; run DBSCAN for comparison
     d. Prefix cluster labels with position group: DF_0, MF_1, FW_2, GK_3, ...
     e. Generate t-SNE 2D and PCA 3D visualizations
  4. Concatenate all four subsets; merge back player metadata
  5. Save:
       data/processed/clustered_players.csv
       data/processed/cluster_profiles.csv
       output/clustering/ — all diagnostic and visualization plots

Cluster label format (globally unique by design):
  Outfield: {POS}_{cluster_integer}   e.g. DF_0, MF_2, FW_1
  GK:       GK_{cluster_integer}      e.g. GK_0, GK_3

DBSCAN NOTE:
  DBSCAN is included for comparison but is not the primary method because:
  - Player performance data is NOT naturally density-separated; players exist
    on continuous spectrums within positions.
  - DBSCAN's "noise" points (label=-1) are problematic for a recruitment tool
    where every player needs a cluster assignment for similarity search.
  - Hyperparameter sensitivity (eps, min_samples) makes stable cluster
    assignment harder to reproduce across seasons.
  - KMeans produces interpretable centroid profiles = actionable for scouts.

Minimum K floors per position (for scouting utility):
  DF: 3  (ball-playing CB / defensive CB / wing-back)
  MF: 4  (DM / CM / AM / box-to-box)
  FW: 3  (target forward / wide attacker / pressing forward)
  GK: 2  (shot-stopper / sweeper-keeper)
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT     = Path(__file__).resolve().parents[1]
DATA     = ROOT / "data/processed/clustering_features.csv"
CLEAN    = ROOT / "data/processed/merged_clean.csv"
OUT_CSV  = ROOT / "data/processed"
OUT_PLOT = ROOT / "output/clustering"
OUT_PLOT.mkdir(parents=True, exist_ok=True)

SEED    = 42
K_RANGE = range(2, 13)

# Minimum cluster count per position — prevents statistically "optimal" K=2
# from collapsing all archetypes into a binary split useless for scouting.
MIN_K = {"DF": 3, "MF": 4, "FW": 3, "GK": 2}


def save(fig, name: str):
    path = OUT_PLOT / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}")


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def run_diagnostics(X: np.ndarray, label: str, min_k: int) -> tuple:
    """
    Test K from 2–12, plot elbow/silhouette/Davies-Bouldin for one group.
    Returns (chosen_k, silhouette_scores, db_scores, inertias).

    K selection: silhouette-optimal K, floored at min_k for scouting utility.
    """
    inertias, silhs, dbs = [], [], []
    print(f"\n  Running diagnostics for {label} ...")
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labs = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhs.append(silhouette_score(X, labs))
        dbs.append(davies_bouldin_score(X, labs))
        print(f"    K={k:2d}  inertia={km.inertia_:9.1f}  "
              f"silhouette={silhs[-1]:.4f}  DB={dbs[-1]:.4f}")

    ks = list(K_RANGE)
    best_sil_k = ks[np.argmax(silhs)]
    best_db_k  = ks[np.argmin(dbs)]
    print(f"  {label} — Best K by silhouette: {best_sil_k} (score={max(silhs):.4f})")
    print(f"  {label} — Best K by Davies-Bouldin: {best_db_k} (score={min(dbs):.4f})")

    chosen_k = max(best_sil_k, min_k)
    if chosen_k != best_sil_k:
        print(f"  {label} — silhouette-optimal K={best_sil_k} floored to "
              f"K={chosen_k} (min_k={min_k} for scouting utility)")
    print(f"  {label} — CHOSEN K: {chosen_k}")

    # Diagnostic plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, vals, title, ylabel in zip(
        axes,
        [inertias, silhs, dbs],
        ["Elbow (Inertia)", "Silhouette Score", "Davies-Bouldin Index"],
        ["Inertia", "Silhouette", "Davies-Bouldin"],
    ):
        ax.plot(ks, vals, marker="o", linewidth=2)
        ax.axvline(chosen_k, color="red", linestyle="--", alpha=0.6,
                   label=f"Chosen K={chosen_k}")
        ax.set_xlabel("K")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(ks)
        ax.legend(fontsize=8)
    fig.suptitle(f"Cluster Diagnostics — {label}", fontsize=14)
    save(fig, f"diagnostics_{label.lower()}.png")

    return chosen_k, silhs, dbs, inertias


# ---------------------------------------------------------------------------
# Single-group clustering pipeline
# ---------------------------------------------------------------------------

def cluster_group(df: pd.DataFrame, feature_cols: list,
                  pos_prefix: str, min_k: int) -> tuple:
    """
    Fit KMeans on one position group. Returns (labeled_df, profiles_df,
    chosen_k, final_silhouette).

    cluster_label column format: "{pos_prefix}_{integer}"  e.g. "MF_2"
    cluster_id column stays as the raw integer from KMeans.predict().
    """
    X = df[feature_cols].fillna(0).values

    chosen_k, _, _, _ = run_diagnostics(X, pos_prefix, min_k)

    # Final model with more restarts for stability
    km = KMeans(n_clusters=chosen_k, random_state=SEED, n_init=20)
    raw_ids = km.fit_predict(X)
    final_sil = silhouette_score(X, raw_ids)
    print(f"\n  {pos_prefix} — Final KMeans K={chosen_k} silhouette={final_sil:.4f}")

    df = df.copy()
    df["cluster_id"]    = raw_ids
    df["cluster_label"] = [f"{pos_prefix}_{i}" for i in raw_ids]

    # Centroid profiles
    centroids = pd.DataFrame(km.cluster_centers_, columns=feature_cols)
    centroids["cluster_id"]    = range(chosen_k)
    centroids["cluster_label"] = [f"{pos_prefix}_{i}" for i in range(chosen_k)]
    centroids["n_players"]     = df["cluster_id"].value_counts().sort_index().values
    centroids["position_group"] = pos_prefix

    print(f"\n  Centroid profiles ({pos_prefix}):")
    print(centroids[feature_cols].round(3).to_string())

    # DBSCAN comparison
    dbscan = DBSCAN(eps=1.5, min_samples=10)
    db_labs = dbscan.fit_predict(X)
    n_db   = len(set(db_labs)) - (1 if -1 in db_labs else 0)
    n_noise = (db_labs == -1).sum()
    print(f"\n  DBSCAN (eps=1.5, min_samples=10) — {pos_prefix}:")
    print(f"    Clusters: {n_db}  |  Noise: {n_noise}/{len(X)} "
          f"({100*n_noise/len(X):.1f}%)")
    print("    → KMeans preferred: no noise labels, interpretable centroids.")

    # t-SNE 2D (plotting only)
    perp = min(30, len(X) // 3)
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=perp,
                max_iter=500, init="pca")
    X_2d = tsne.fit_transform(X)
    fig, ax = plt.subplots(figsize=(10, 7))
    sc = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=raw_ids,
                    cmap="tab10", alpha=0.7, s=20)
    plt.colorbar(sc, ax=ax, label="Cluster ID")
    ax.set_title(f"t-SNE — {pos_prefix} (K={chosen_k})", fontsize=13)
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    save(fig, f"tsne_{pos_prefix.lower()}.png")

    # PCA 3D (plotting only)
    pca3 = PCA(n_components=3, random_state=SEED)
    X_3d = pca3.fit_transform(X)
    expl = pca3.explained_variance_ratio_.sum()
    fig  = plt.figure(figsize=(11, 8))
    ax3  = fig.add_subplot(111, projection="3d")
    colors = plt.cm.tab10(raw_ids / max(raw_ids.max(), 1))
    ax3.scatter(X_3d[:, 0], X_3d[:, 1], X_3d[:, 2], c=colors, alpha=0.6, s=15)
    ax3.set_title(f"PCA 3D — {pos_prefix} (K={chosen_k}, {expl:.1%} var)", fontsize=12)
    ax3.set_xlabel("PC1"); ax3.set_ylabel("PC2"); ax3.set_zlabel("PC3")
    save(fig, f"pca3d_{pos_prefix.lower()}.png")

    return df, centroids, chosen_k, final_sil


# ---------------------------------------------------------------------------
# Cluster naming heuristics (position-aware)
# ---------------------------------------------------------------------------

def assign_cluster_names(profiles: pd.DataFrame,
                          feature_cols: list, pos_prefix: str) -> dict:
    """
    Suggest descriptive archetype names from centroid values.
    Returns dict: cluster_label_string → suggested_name_string.
    All names are suggestions only; final naming is manual.
    """
    names = {}

    for _, row in profiles.iterrows():
        label = str(row["cluster_label"])
        feat  = pd.to_numeric(row[feature_cols], errors="coerce")
        top3  = feat.nlargest(3).index.tolist()

        if pos_prefix == "DF":
            if "prgp_p90" in top3 or "kp_p90" in top3:
                name = f"ball_playing_cb_{label}"
            elif "tkl_p90" in top3 or "int_p90" in top3:
                name = f"ball_winning_cb_{label}"
            elif "prgc_p90" in top3 or "carries_p90" in top3:
                name = f"progressive_fullback_{label}"
            elif "gls_p90" in top3 or "ast_p90" in top3:
                name = f"attacking_fullback_{label}"
            else:
                name = f"defensive_block_{label}"

        elif pos_prefix == "MF":
            if "tkl_p90" in top3 or "int_p90" in top3:
                if "prgp_p90" in top3 or "touches_p90" in top3:
                    name = f"box_to_box_{label}"
                else:
                    name = f"defensive_mid_{label}"
            elif "gls_p90" in top3 or "xg_p90" in top3:
                name = f"attacking_mid_{label}"
            elif "prgp_p90" in top3 or "kp_p90" in top3 or "sca90" in top3:
                name = f"creative_playmaker_{label}"
            elif "prgc_p90" in top3 or "carries_p90" in top3:
                name = f"progressive_carrier_mid_{label}"
            else:
                name = f"balanced_mid_{label}"

        elif pos_prefix == "FW":
            if "gls_p90" in top3 or "xg_p90" in top3:
                if "tkl_p90" in top3 or "int_p90" in top3:
                    name = f"pressing_forward_{label}"
                else:
                    name = f"clinical_striker_{label}"
            elif "ast_p90" in top3 or "xag_p90" in top3 or "kp_p90" in top3:
                name = f"creative_wide_forward_{label}"
            elif "prgc_p90" in top3 or "carries_p90" in top3:
                name = f"dribbling_forward_{label}"
            else:
                name = f"wide_attacker_{label}"

        else:  # GK
            top1 = feat.idxmax()
            if "Save%" in top1:
                name = f"shot_stopper_{label}"
            elif "AvgDist" in top1 or "#OPA" in top1:
                name = f"sweeper_keeper_{label}"
            elif "Stp" in top1:
                name = f"cross_dominant_{label}"
            elif "PSxG" in top1:
                name = f"overperforming_{label}"
            else:
                name = f"standard_gk_{label}"

        names[label] = name

    return names


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("SCRIPT 04 — Clustering (per-position-group)")
    print("=" * 60)

    print("\n[1/5] Loading data ...")
    feat_df  = pd.read_csv(DATA)
    clean_df = pd.read_csv(CLEAN)
    print(f"  Clustering features: {len(feat_df)} rows")
    print(f"  Merged clean:        {len(clean_df)} rows")

    outfield_feature_cols = [
        "gls_p90", "ast_p90", "xg_p90", "xag_p90",
        "prgc_p90", "prgp_p90", "prgr_p90",
        "tkl_p90", "int_p90",
        "kp_p90", "sca90", "gca90",
        "touches_p90", "carries_p90",
    ]
    gk_feature_cols = [
        c for c in ["GA90", "Save%", "psxg_diff_p90",
                    "#OPA/90", "AvgDist", "Stp%", "CS%"]
        if c in feat_df.columns
    ]

    # ------------------------------------------------------------------
    # 2. Split into four position-group subsets
    # ------------------------------------------------------------------
    print("\n[2/5] Splitting by position group ...")
    subsets = {pos: feat_df[feat_df["position_group"] == pos].copy()
               for pos in ["DF", "MF", "FW", "GK"]}
    for pos, sub in subsets.items():
        print(f"  {pos}: {len(sub)} players")

    # ------------------------------------------------------------------
    # 3. Cluster each outfield position independently
    # ------------------------------------------------------------------
    print("\n[3/5] Clustering DF / MF / FW independently ...")
    labeled_parts  = []
    all_profiles   = []
    results_summary = {}

    for pos in ["DF", "MF", "FW"]:
        df_pos = subsets[pos]
        print(f"\n{'─'*50}")
        print(f"  Position group: {pos}  (n={len(df_pos)})")
        print(f"{'─'*50}")
        df_labeled, profiles, chosen_k, final_sil = cluster_group(
            df_pos, outfield_feature_cols, pos, MIN_K[pos]
        )
        # Descriptive name suggestions
        name_map = assign_cluster_names(profiles, outfield_feature_cols, pos)
        df_labeled["archetype_suggestion"] = df_labeled["cluster_label"].map(name_map)
        profiles["archetype_suggestion"]   = profiles["cluster_label"].map(name_map)

        print(f"\n  {pos} — Suggested archetypes:")
        for lbl, aname in name_map.items():
            n = (df_labeled["cluster_label"] == lbl).sum()
            print(f"    {lbl}: {aname}  (n={n})")

        labeled_parts.append(df_labeled)
        all_profiles.append(profiles)
        results_summary[pos] = {"k": chosen_k, "sil": final_sil}

    # ------------------------------------------------------------------
    # 4. Cluster GK
    # ------------------------------------------------------------------
    print(f"\n{'─'*50}")
    print("  Position group: GK")
    print(f"{'─'*50}")
    df_gk = subsets["GK"]
    if len(gk_feature_cols) >= 2 and len(df_gk) >= MIN_K["GK"] * 5:
        df_gk_labeled, gk_profiles, gk_k, gk_sil = cluster_group(
            df_gk, gk_feature_cols, "GK", MIN_K["GK"]
        )
        gk_names = assign_cluster_names(gk_profiles, gk_feature_cols, "GK")
        df_gk_labeled["archetype_suggestion"] = df_gk_labeled["cluster_label"].map(gk_names)
        gk_profiles["archetype_suggestion"]   = gk_profiles["cluster_label"].map(gk_names)
        print(f"\n  GK — Suggested archetypes:")
        for lbl, aname in gk_names.items():
            n = (df_gk_labeled["cluster_label"] == lbl).sum()
            print(f"    {lbl}: {aname}  (n={n})")
    else:
        print("  Insufficient GK data — assigning single cluster.")
        df_gk_labeled = df_gk.copy()
        df_gk_labeled["cluster_id"]           = 0
        df_gk_labeled["cluster_label"]        = "GK_0"
        df_gk_labeled["archetype_suggestion"] = "standard_gk_GK_0"
        gk_profiles = pd.DataFrame()
        gk_k, gk_sil = 1, 0.0

    labeled_parts.append(df_gk_labeled)
    if not gk_profiles.empty:
        all_profiles.append(gk_profiles)
    results_summary["GK"] = {"k": gk_k, "sil": gk_sil}

    # ------------------------------------------------------------------
    # 5. Recombine and save
    # ------------------------------------------------------------------
    print("\n[4/5] Recombining and saving outputs ...")
    all_clustered = pd.concat(labeled_parts, axis=0, ignore_index=True)

    # Merge back full player metadata from merged_clean
    player_info = clean_df[[
        "Player", "Squad", "age", "position_group", "league_name",
        "market_value_in_eur", "highest_market_value_in_eur",
        "nationality", "tm_sub_position", "Min", "90s",
    ]].copy()
    clustered_final = all_clustered.merge(
        player_info, on=["Player", "Squad", "age", "position_group"],
        how="left", suffixes=("", "_info")
    )
    drop_cols = [c for c in clustered_final.columns if c.endswith("_info")]
    clustered_final = clustered_final.drop(columns=drop_cols)

    clustered_final.to_csv(OUT_CSV / "clustered_players.csv", index=False)
    print(f"  clustered_players.csv: {len(clustered_final)} rows")
    print(f"  Unique cluster labels: {sorted(clustered_final['cluster_label'].unique())}")

    combined_profiles = pd.concat(all_profiles, axis=0, ignore_index=True)
    combined_profiles.to_csv(OUT_CSV / "cluster_profiles.csv", index=False)
    print(f"  cluster_profiles.csv: {len(combined_profiles)} centroids")

    # Cluster size bar chart
    fig, ax = plt.subplots(figsize=(14, 5))
    size_df = (clustered_final.groupby(["position_group", "cluster_label"])
               .size().reset_index(name="count")
               .sort_values(["position_group", "cluster_label"]))
    palette = {"DF": "#4878d0", "MF": "#6acc65", "FW": "#ee854a", "GK": "#956cb4"}
    bar_colors = [palette.get(r["position_group"], "#aaa") for _, r in size_df.iterrows()]
    bars = ax.bar(range(len(size_df)), size_df["count"],
                  color=bar_colors, edgecolor="white")
    ax.set_xticks(range(len(size_df)))
    ax.set_xticklabels(size_df["cluster_label"], rotation=45, ha="right", fontsize=9)
    ax.set_title("Cluster Sizes by Position Group", fontsize=13)
    ax.set_ylabel("Number of Players")
    for bar, val in zip(bars, size_df["count"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                val, ha="center", va="bottom", fontsize=8)
    # Legend for position colours
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=p) for p, c in palette.items()]
    ax.legend(handles=legend_elements, title="Position")
    save(fig, "cluster_sizes.png")

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    print("\n[5/5] Report")
    print("=" * 60)
    for pos, res in results_summary.items():
        print(f"  {pos:3s}  K={res['k']}  silhouette={res['sil']:.4f}")
    print()
    print(clustered_final.groupby(["position_group", "cluster_label"])
          .size().to_string())


if __name__ == "__main__":
    main()
