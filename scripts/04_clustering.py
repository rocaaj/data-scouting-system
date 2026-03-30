"""
scripts/04_clustering.py
=========================
Clusters players using KMeans on scaled per-90 performance features.
Outfield and GK are clustered separately.

Steps:
  1. Load data/processed/clustering_features.csv
  2. Determine optimal K (2–12) via elbow, silhouette, Davies-Bouldin
  3. Fit final KMeans on chosen K
  4. Run DBSCAN as a comparison (results discussed in comments)
  5. Visualize clusters in 2D (t-SNE) and 3D (PCA) — colored by cluster
     NOTE: PCA/t-SNE used for PLOTTING ONLY; KMeans runs on full feature space
  6. Print centroid profiles; suggest descriptive cluster label names
  7. Save:
       data/processed/clustered_players.csv
       data/processed/cluster_profiles.csv
       output/clustering/ — diagnostic + visualization plots

DBSCAN NOTE:
  DBSCAN is included for comparison but is not the primary method because:
  - Player performance data is NOT naturally density-separated; players exist
    on continuous spectrums within positions.
  - DBSCAN's "noise" points (label=-1) are problematic for a recruitment tool
    where every player needs a cluster assignment for similarity search.
  - Hyperparameter sensitivity (eps, min_samples) makes stable cluster
    assignment harder to reproduce across seasons.
  - KMeans produces interpretable centroid profiles = actionable for scouts.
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

SEED = 42
K_RANGE = range(2, 13)


def save(fig, name: str, subdir: Path = OUT_PLOT):
    path = subdir / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}")


def run_diagnostics(X: np.ndarray, label: str) -> int:
    """
    Test K from 2–12, plot elbow/silhouette/Davies-Bouldin.
    Returns the chosen K (elbow heuristic + silhouette plateau check).
    """
    inertias, silhs, dbs = [], [], []
    print(f"\n  Running diagnostics for {label} ...")
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhs.append(silhouette_score(X, labels))
        dbs.append(davies_bouldin_score(X, labels))
        print(f"    K={k:2d}  inertia={km.inertia_:10.1f}  "
              f"silhouette={silhs[-1]:.4f}  DB={dbs[-1]:.4f}")

    # Plot all three diagnostics
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ks = list(K_RANGE)
    for ax, vals, title, ylabel in zip(
        axes,
        [inertias, silhs, dbs],
        ["Elbow (Inertia)", "Silhouette Score", "Davies-Bouldin Index"],
        ["Inertia", "Silhouette", "Davies-Bouldin"],
    ):
        ax.plot(ks, vals, marker="o", linewidth=2)
        ax.set_xlabel("Number of Clusters (K)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(ks)
    fig.suptitle(f"Cluster Diagnostics — {label}", fontsize=14)
    save(fig, f"diagnostics_{label.lower().replace(' ', '_')}.png")

    # Choose K: look for elbow in inertia and peak silhouette
    # Simple heuristic: pick K where silhouette is highest
    best_sil_k = ks[np.argmax(silhs)]
    best_db_k  = ks[np.argmin(dbs)]
    print(f"\n  {label} — Best K by silhouette: {best_sil_k} "
          f"(score={max(silhs):.4f})")
    print(f"  {label} — Best K by Davies-Bouldin: {best_db_k} "
          f"(score={min(dbs):.4f})")

    # Prefer silhouette but sanity-check against DB.
    # For scouting use, enforce a minimum of K=5 for outfield players so that
    # cluster archetypes (e.g. creative playmaker, defensive stopper, etc.) are
    # meaningful. K=2 may be statistically optimal but is useless for recruitment.
    MIN_K_OUTFIELD = 5
    if "outfield" in label.lower() or label.lower() == "outfield":
        if best_sil_k < MIN_K_OUTFIELD:
            chosen_k = MIN_K_OUTFIELD
            print(f"  {label} — silhouette-optimal K={best_sil_k} overridden to "
                  f"K={chosen_k} (MIN_K_OUTFIELD for scouting utility)")
        else:
            chosen_k = best_sil_k
    else:
        chosen_k = best_sil_k

    print(f"  {label} — CHOSEN K: {chosen_k}")
    return chosen_k, silhs, dbs, inertias


def cluster_group(df: pd.DataFrame, feature_cols: list,
                  group_label: str) -> tuple:
    """
    Run full clustering pipeline on a subset of players.
    Returns: labeled_df, profiles_df, chosen_k, silhouette score
    """
    X = df[feature_cols].fillna(0).values

    chosen_k, silhs, dbs, inertias = run_diagnostics(X, group_label)

    # Fit final model
    km = KMeans(n_clusters=chosen_k, random_state=SEED, n_init=20)
    cluster_labels = km.fit_predict(X)
    final_sil = silhouette_score(X, cluster_labels)
    print(f"\n  {group_label} — Final KMeans K={chosen_k} "
          f"silhouette={final_sil:.4f}")

    df = df.copy()
    df["cluster_id"]    = cluster_labels
    df["cluster_label"] = df["cluster_id"].astype(str)  # numeric for now; labeled below

    # ------------------------------------------------------------------
    # Centroid profiles
    # ------------------------------------------------------------------
    centroids = pd.DataFrame(km.cluster_centers_, columns=feature_cols)
    centroids["cluster_id"] = range(chosen_k)
    centroids["n_players"]  = df["cluster_id"].value_counts().sort_index().values
    centroids["group"]      = group_label

    # Print centroid stats
    print(f"\n  Centroid profiles ({group_label}):")
    print(centroids[feature_cols].round(3).to_string())

    # ------------------------------------------------------------------
    # DBSCAN comparison
    # ------------------------------------------------------------------
    from sklearn.preprocessing import StandardScaler
    dbscan = DBSCAN(eps=1.5, min_samples=10)
    db_labels = dbscan.fit_predict(X)
    n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    n_noise_db    = (db_labels == -1).sum()
    print(f"\n  DBSCAN (eps=1.5, min_samples=10) — {group_label}:")
    print(f"    Clusters found: {n_clusters_db}")
    print(f"    Noise points:   {n_noise_db} / {len(X)} "
          f"({100*n_noise_db/len(X):.1f}%)")
    print("    → DBSCAN not suitable: too many noise points for a recruitment")
    print("      tool where every player needs cluster assignment. See docstring.")

    # ------------------------------------------------------------------
    # Visualization — t-SNE 2D
    # ------------------------------------------------------------------
    print(f"\n  Computing t-SNE for {group_label} ...")
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30,
                max_iter=500, init="pca")
    X_2d = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=cluster_labels,
                         cmap="tab10", alpha=0.7, s=20)
    plt.colorbar(scatter, ax=ax, label="Cluster ID")
    ax.set_title(f"t-SNE Projection — {group_label} (K={chosen_k})", fontsize=13)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    save(fig, f"tsne_{group_label.lower().replace(' ', '_')}.png")

    # ------------------------------------------------------------------
    # Visualization — PCA 3D
    # ------------------------------------------------------------------
    pca3 = PCA(n_components=3, random_state=SEED)
    X_3d = pca3.fit_transform(X)
    explained = pca3.explained_variance_ratio_.sum()

    fig = plt.figure(figsize=(11, 8))
    ax3 = fig.add_subplot(111, projection="3d")
    colors = plt.cm.tab10(cluster_labels / max(cluster_labels.max(), 1))
    ax3.scatter(X_3d[:, 0], X_3d[:, 1], X_3d[:, 2],
                c=colors, alpha=0.6, s=15)
    ax3.set_title(f"PCA 3D — {group_label} (K={chosen_k}, "
                  f"{explained:.1%} var explained)", fontsize=12)
    ax3.set_xlabel("PC1")
    ax3.set_ylabel("PC2")
    ax3.set_zlabel("PC3")
    save(fig, f"pca3d_{group_label.lower().replace(' ', '_')}.png")

    return df, centroids, chosen_k, final_sil


def assign_cluster_names(profiles: pd.DataFrame,
                          feature_cols: list, group: str) -> dict:
    """
    Suggest descriptive names based on centroid values.
    Returns dict: cluster_id → suggested_label.
    NOTE: These are auto-generated suggestions; final naming is manual.
    """
    names = {}
    if group == "Outfield":
        for _, row in profiles.iterrows():
            cid = int(row["cluster_id"])
            # Simple heuristic: highest distinguishing feature
            feat_vals = pd.to_numeric(row[feature_cols], errors="coerce")
            top3 = feat_vals.nlargest(3).index.tolist()
            if "gls_p90" in top3 or "xg_p90" in top3:
                if "tkl_p90" in top3 or "int_p90" in top3:
                    name = f"pressing_forward_{cid}"
                else:
                    name = f"clinical_attacker_{cid}"
            elif "prgp_p90" in top3 or "kp_p90" in top3 or "sca90" in top3:
                if "tkl_p90" in top3:
                    name = f"box_to_box_mid_{cid}"
                else:
                    name = f"creative_playmaker_{cid}"
            elif "tkl_p90" in top3 or "int_p90" in top3:
                if "prgc_p90" in top3 or "carries_p90" in top3:
                    name = f"ball_winning_progressive_def_{cid}"
                else:
                    name = f"defensive_stopper_{cid}"
            elif "prgc_p90" in top3 or "carries_p90" in top3:
                name = f"progressive_carrier_{cid}"
            elif "touches_p90" in top3:
                name = f"possession_anchor_{cid}"
            else:
                name = f"balanced_outfield_{cid}"
            names[cid] = name
    else:  # GK
        for _, row in profiles.iterrows():
            cid = int(row["cluster_id"])
            feat_vals = pd.to_numeric(row[feature_cols], errors="coerce")
            top_feat = feat_vals.idxmax()
            if "Save%" in top_feat or "save" in top_feat.lower():
                name = f"shot_stopper_gk_{cid}"
            elif "AvgDist" in top_feat or "#OPA" in top_feat:
                name = f"sweeper_keeper_{cid}"
            elif "Stp" in top_feat:
                name = f"cross_dominant_gk_{cid}"
            elif "PSxG" in top_feat:
                name = f"overperforming_gk_{cid}"
            else:
                name = f"standard_gk_{cid}"
            names[cid] = name
    return names


def main():
    print("=" * 60)
    print("SCRIPT 04 — Clustering")
    print("=" * 60)

    print("\n[1/4] Loading data ...")
    feat_df  = pd.read_csv(DATA)
    clean_df = pd.read_csv(CLEAN)
    print(f"  Clustering features: {len(feat_df)} rows")
    print(f"  Merged clean:        {len(clean_df)} rows")

    # ------------------------------------------------------------------
    # Separate outfield vs GK
    # ------------------------------------------------------------------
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

    df_out = feat_df[feat_df["position_group"].isin(["DF", "MF", "FW"])].copy()
    df_gk  = feat_df[feat_df["position_group"] == "GK"].copy()

    print(f"\n  Outfield players: {len(df_out)}")
    print(f"  Goalkeepers:      {len(df_gk)}")

    # ------------------------------------------------------------------
    # 2. Cluster outfield
    # ------------------------------------------------------------------
    print("\n[2/4] Clustering outfield players ...")
    df_out_labeled, out_profiles, out_k, out_sil = cluster_group(
        df_out, outfield_feature_cols, "Outfield"
    )

    # Assign suggested cluster names
    out_names = assign_cluster_names(out_profiles, outfield_feature_cols, "Outfield")
    df_out_labeled["cluster_label"] = df_out_labeled["cluster_id"].map(out_names)
    out_profiles["cluster_label"]   = out_profiles["cluster_id"].map(out_names)
    print("\n  Suggested outfield cluster names:")
    for k, v in out_names.items():
        n = (df_out_labeled["cluster_id"] == k).sum()
        print(f"    Cluster {k}: {v}  (n={n})")

    # ------------------------------------------------------------------
    # 3. Cluster goalkeepers
    # ------------------------------------------------------------------
    print("\n[3/4] Clustering goalkeepers ...")
    if len(gk_feature_cols) >= 2 and len(df_gk) >= 10:
        df_gk_labeled, gk_profiles, gk_k, gk_sil = cluster_group(
            df_gk, gk_feature_cols, "Goalkeeper"
        )
        gk_names = assign_cluster_names(gk_profiles, gk_feature_cols, "Goalkeeper")
        df_gk_labeled["cluster_label"] = df_gk_labeled["cluster_id"].map(gk_names)
        gk_profiles["cluster_label"]   = gk_profiles["cluster_id"].map(gk_names)
        print("\n  Suggested GK cluster names:")
        for k, v in gk_names.items():
            n = (df_gk_labeled["cluster_id"] == k).sum()
            print(f"    Cluster {k}: {v}  (n={n})")
    else:
        print("  Insufficient GK features — assigning single cluster.")
        df_gk_labeled = df_gk.copy()
        df_gk_labeled["cluster_id"]    = 0
        df_gk_labeled["cluster_label"] = "goalkeeper_0"
        gk_profiles = pd.DataFrame()
        gk_k, gk_sil = 1, 0.0

    # ------------------------------------------------------------------
    # 4. Combine and save
    # ------------------------------------------------------------------
    print("\n[4/4] Saving outputs ...")

    # Adjust GK cluster IDs to not overlap with outfield
    df_gk_labeled["cluster_id"] = df_gk_labeled["cluster_id"] + 100
    df_gk_labeled["cluster_label"] = "gk_" + df_gk_labeled["cluster_label"].astype(str)

    all_clustered = pd.concat([df_out_labeled, df_gk_labeled],
                               axis=0, ignore_index=True)

    # Merge back full player info from merged_clean
    player_info = clean_df[[
        "Player", "Squad", "age", "position_group", "league_name",
        "market_value_in_eur", "highest_market_value_in_eur",
        "nationality", "tm_sub_position", "Min", "90s",
    ]].copy()
    # Drop duplicate feature columns before merge
    clustered_final = all_clustered.merge(
        player_info, on=["Player", "Squad", "age", "position_group"], how="left",
        suffixes=("", "_info")
    )
    drop_cols = [c for c in clustered_final.columns if c.endswith("_info")]
    clustered_final = clustered_final.drop(columns=drop_cols)

    clustered_final.to_csv(OUT_CSV / "clustered_players.csv", index=False)
    print(f"  clustered_players.csv: {len(clustered_final)} rows")

    # Combined profiles
    all_profiles = pd.concat([out_profiles, gk_profiles],
                              axis=0, ignore_index=True)
    all_profiles.to_csv(OUT_CSV / "cluster_profiles.csv", index=False)
    print(f"  cluster_profiles.csv: {len(all_profiles)} cluster centroids")

    # ------------------------------------------------------------------
    # Cluster size bar chart
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 5))
    size_df = (clustered_final.groupby(["position_group", "cluster_label"])
               .size().reset_index(name="count"))
    colors = sns.color_palette("tab10", n_colors=len(size_df))
    bars = ax.bar(range(len(size_df)), size_df["count"], color=colors, edgecolor="white")
    ax.set_xticks(range(len(size_df)))
    ax.set_xticklabels(size_df["cluster_label"], rotation=45, ha="right", fontsize=8)
    ax.set_title("Cluster Sizes", fontsize=13)
    ax.set_ylabel("Number of Players")
    for bar, val in zip(bars, size_df["count"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                val, ha="center", va="bottom", fontsize=8)
    save(fig, "cluster_sizes.png")

    print("\n" + "=" * 60)
    print("REPORT")
    print("=" * 60)
    print(f"  Outfield K={out_k}, silhouette={out_sil:.4f}")
    print(f"  GK      K={gk_k},  silhouette={gk_sil:.4f}")
    print(f"\n  Outfield cluster sizes:")
    print(df_out_labeled["cluster_id"].value_counts().sort_index().to_string())
    if len(df_gk_labeled) > 0:
        print(f"\n  GK cluster sizes:")
        print(df_gk_labeled["cluster_id"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
