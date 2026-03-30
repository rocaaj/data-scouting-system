"""
scripts/06_similarity.py
=========================
Cosine similarity-based player replacement ranking.

Uses similarity_features.csv (per-90 stats + age + position_group, no value)
and clustered_players.csv to compute a cosine similarity matrix across outfield
players and return ranked replacement candidates.

Outputs:
  data/processed/similarity_matrix.npy
  output/similarity/similarity_results_showcase.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT       = Path(__file__).resolve().parents[1]
SIM_FEATS  = ROOT / "data/processed/similarity_features.csv"
CLUSTERED  = ROOT / "data/processed/clustered_players.csv"
PREDS      = ROOT / "output/regression/predictions.csv"
OUT_DATA   = ROOT / "data/processed"
OUT_SIM    = ROOT / "output/similarity"
OUT_SIM.mkdir(parents=True, exist_ok=True)


def load_data() -> tuple:
    """Load similarity features, cluster assignments, and predictions."""
    sim_df  = pd.read_csv(SIM_FEATS)
    clust_df = pd.read_csv(CLUSTERED)
    preds_df = pd.read_csv(PREDS) if PREDS.exists() else None
    return sim_df, clust_df, preds_df


def build_feature_matrix(sim_df: pd.DataFrame,
                          clust_df: pd.DataFrame) -> tuple:
    """
    Merge similarity features with cluster assignments.
    Returns (merged_df, feature_matrix, feature_cols).
    Only outfield players (DF/MF/FW) are included; GK handled separately.
    """
    # Identify numeric feature columns (exclude identity/label cols)
    id_cols = {"Player", "Squad", "age", "position_group", "league_name",
               "market_value_in_eur", "Min"}
    feature_cols = [c for c in sim_df.columns
                    if c not in id_cols
                    and pd.api.types.is_numeric_dtype(sim_df[c])]

    # Merge with cluster info
    merged = sim_df.merge(
        clust_df[["Player", "Squad", "cluster_id", "cluster_label",
                  "market_value_in_eur", "nationality", "tm_sub_position",
                  "Min", "90s"]],
        on=["Player", "Squad"],
        how="left",
        suffixes=("", "_clust"),
    )
    # Resolve duplicated columns
    for col in list(merged.columns):
        if col.endswith("_clust"):
            orig = col[:-6]
            if orig in merged.columns:
                merged[orig] = merged[orig].fillna(merged[col])
            merged = merged.drop(columns=[col])

    # Outfield only for cosine similarity matrix
    outfield = merged[merged["position_group"].isin(["DF", "MF", "FW"])].copy()
    outfield = outfield.reset_index(drop=True)

    X = outfield[feature_cols].fillna(0).values.astype(float)

    return outfield, X, feature_cols


def get_replacements(
    player_name: str,
    player_df: pd.DataFrame,
    sim_matrix: np.ndarray,
    preds_df: pd.DataFrame = None,
    n: int = 10,
    same_cluster: bool = True,
    max_age: float = None,
    min_minutes: float = 500,
    exclude_same_club: bool = True,
) -> pd.DataFrame:
    """
    Return top-N replacement candidates for a given player.

    Parameters
    ----------
    player_name    : str — player name to look up (case-insensitive substring match)
    player_df      : DataFrame — outfield players with cluster assignments
    sim_matrix     : np.ndarray — cosine similarity matrix (N × N)
    preds_df       : DataFrame — XGBoost predictions (optional, for value_delta)
    n              : int — number of candidates to return
    same_cluster   : bool — restrict to same cluster if True
    max_age        : float — maximum age filter (None = no filter)
    min_minutes    : float — minimum minutes played filter
    exclude_same_club: bool — exclude players from the same club

    Returns
    -------
    DataFrame with columns:
      player_name, club, age, position, cluster_label, similarity_score,
      market_value_euros, predicted_value, value_delta
    where value_delta = market_value - predicted_value
      (negative value_delta = potentially undervalued; predicted > actual)
    """
    # Find the query player
    mask = player_df["Player"].str.lower().str.contains(
        player_name.lower(), regex=False
    )
    if not mask.any():
        print(f"  WARNING: '{player_name}' not found in similarity index.")
        return pd.DataFrame()

    # If multiple matches, use the one with most minutes
    query_candidates = player_df[mask]
    query_row = query_candidates.sort_values("Min", ascending=False).iloc[0]
    query_idx = query_row.name
    query_club = query_row["Squad"]
    # Use cluster_label (string, globally unique after per-position prefixing e.g.
    # "DF_0", "MF_2") rather than cluster_id (integer, reused across positions).
    query_cluster_label = query_row.get("cluster_label", "")

    print(f"\n  Query: {query_row['Player']} | cluster={query_cluster_label} | "
          f"club={query_club} | age={query_row['age']:.1f}")

    # Similarity scores for this player against all others
    sims = sim_matrix[query_idx].copy()
    sims[query_idx] = -1  # exclude self

    # Build candidate DataFrame
    candidates = player_df.copy()
    candidates["similarity_score"] = sims

    # Apply filters
    candidates = candidates[candidates["similarity_score"] > 0]

    if exclude_same_club:
        candidates = candidates[candidates["Squad"] != query_club]

    # String equality on cluster_label — globally unique across all positions
    # because labels are prefixed with position group (DF_0, MF_1, FW_2, GK_0).
    if same_cluster and query_cluster_label:
        candidates = candidates[candidates["cluster_label"] == query_cluster_label]

    if max_age is not None:
        candidates = candidates[candidates["age"] <= max_age]

    min_min = pd.to_numeric(candidates["Min"], errors="coerce").fillna(0)
    candidates = candidates[min_min >= min_minutes]

    # Sort by similarity
    candidates = candidates.sort_values("similarity_score", ascending=False)

    # Merge predicted values if available
    if preds_df is not None:
        pred_lookup = preds_df[["Player", "Squad", "predicted_value"]].copy()
        candidates = candidates.merge(pred_lookup, on=["Player", "Squad"], how="left")
    else:
        candidates["predicted_value"] = np.nan

    # value_delta = actual market value - predicted value
    # Negative = model predicts MORE than actual → potentially undervalued
    candidates["market_value_euros"] = pd.to_numeric(
        candidates["market_value_in_eur"], errors="coerce"
    )
    candidates["value_delta"] = (
        candidates["market_value_euros"] - candidates["predicted_value"]
    )

    output_cols = [
        "Player", "Squad", "age", "position_group", "tm_sub_position",
        "cluster_label", "similarity_score",
        "market_value_euros", "predicted_value", "value_delta",
    ]
    available = [c for c in output_cols if c in candidates.columns]
    result = candidates[available].head(n).reset_index(drop=True)
    result.columns = [
        c if c != "Player" else "player_name" for c in result.columns
    ]
    result = result.rename(columns={
        "Squad": "club",
        "position_group": "position",
        "tm_sub_position": "sub_position",
    })
    return result


def main():
    print("=" * 60)
    print("SCRIPT 06 — Similarity")
    print("=" * 60)

    print("\n[1/4] Loading data ...")
    sim_df, clust_df, preds_df = load_data()
    print(f"  Similarity features: {len(sim_df)} rows")
    print(f"  Clustered players:   {len(clust_df)} rows")
    if preds_df is not None:
        print(f"  Predictions:         {len(preds_df)} rows")

    print("\n[2/4] Building feature matrix ...")
    player_df, X, feature_cols = build_feature_matrix(sim_df, clust_df)
    print(f"  Outfield players for similarity: {len(player_df)}")
    print(f"  Feature dimensions: {X.shape[1]}")

    print("\n[3/4] Computing cosine similarity matrix ...")
    sim_matrix = cosine_similarity(X)
    np.save(OUT_DATA / "similarity_matrix.npy", sim_matrix)
    print(f"  similarity_matrix.npy saved: {sim_matrix.shape}")

    # ------------------------------------------------------------------
    # 4. Showcase examples
    # ------------------------------------------------------------------
    print("\n[4/4] Running showcase examples ...")

    # Find example players for each archetype
    # 1. High-profile attacker
    # 2. Deep-lying playmaker (DM/CM with high progressive passes)
    # 3. Ball-winning midfielder (high tackles + interceptions)

    # Identify showcase players from the data
    outfield = player_df.copy()

    # High-profile attacker: forward with high market value
    fw_candidates = outfield[outfield["position_group"] == "FW"].copy()
    if "market_value_in_eur" in fw_candidates.columns:
        fw_candidates["mv_num"] = pd.to_numeric(
            fw_candidates["market_value_in_eur"], errors="coerce"
        )
        attacker = fw_candidates.nlargest(5, "mv_num")["Player"].iloc[0]
    else:
        attacker = "Kylian Mbappé"

    # Deep-lying playmaker: midfielder with high prgp_p90 and prgc_p90
    mid_candidates = outfield[outfield["position_group"] == "MF"].copy()
    if "prgp_p90" in mid_candidates.columns:
        mid_candidates["prgp_num"] = pd.to_numeric(
            mid_candidates["prgp_p90"], errors="coerce"
        )
        playmaker = mid_candidates.nlargest(10, "prgp_num")["Player"].iloc[5]
    else:
        playmaker = "Rodri"

    # Ball-winning midfielder: midfielder with high tkl_p90 + int_p90
    if "tkl_p90" in mid_candidates.columns and "int_p90" in mid_candidates.columns:
        mid_candidates["press_score"] = (
            pd.to_numeric(mid_candidates["tkl_p90"], errors="coerce").fillna(0) +
            pd.to_numeric(mid_candidates["int_p90"], errors="coerce").fillna(0)
        )
        ball_winner = mid_candidates.nlargest(10, "press_score")["Player"].iloc[0]
    else:
        ball_winner = "Declan Rice"

    print(f"\n  Showcase player 1 (attacker):    {attacker}")
    print(f"  Showcase player 2 (playmaker):   {playmaker}")
    print(f"  Showcase player 3 (ball-winner): {ball_winner}")

    showcase_results = []
    for player_name, role, k_n in [
        (attacker,    "high_profile_attacker",    10),
        (playmaker,   "deep_lying_playmaker",     10),
        (ball_winner, "ball_winning_midfielder",  10),
    ]:
        result = get_replacements(
            player_name=player_name,
            player_df=player_df,
            sim_matrix=sim_matrix,
            preds_df=preds_df,
            n=k_n,
            same_cluster=True,
            min_minutes=500,
            exclude_same_club=True,
        )
        if not result.empty:
            result["showcase_role"] = role
            result["query_player"]  = player_name
            showcase_results.append(result)
            print(f"\n  Top replacements for '{player_name}' ({role}):")
            print(result[["player_name", "club", "age", "similarity_score",
                           "market_value_euros"]].to_string(index=False))

    if showcase_results:
        showcase_df = pd.concat(showcase_results, axis=0, ignore_index=True)
        out_path = OUT_SIM / "similarity_results_showcase.csv"
        showcase_df.to_csv(out_path, index=False)
        print(f"\n  similarity_results_showcase.csv: {len(showcase_df)} rows")

    print("\n✓ Script 06 complete.")


if __name__ == "__main__":
    main()
