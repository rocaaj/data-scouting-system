"""
scripts/03_feature_engineering.py
===================================
Creates three feature sets from data/processed/merged_clean.csv:
  1. clustering_features.csv  — per-90 performance stats only (scaled per position group)
  2. regression_features.csv  — clustering features + age/league/position/minutes/nationality
  3. similarity_features.csv  — clustering features + age + position_group (NO league/nationality)

LEAKAGE GUARDRAIL
-----------------
market_value_in_eur and highest_market_value_in_eur NEVER appear in
clustering_features or similarity_features.
They appear in regression_features ONLY as the TARGET (log1p-transformed),
never as an input feature.

COLUMN MAPPING DECISIONS (from actual data inspection)
-------------------------------------------------------
Conceptual feature          →  Actual column(s) used
-----------------------------------------------------------
goals                       →  Gls (cumulative); per-90 = Gls / 90s
assists                     →  Ast; per-90 = Ast / 90s
xG                          →  xG; per-90 = xG / 90s
xA (xAG in FBref)           →  xAG; per-90 = xAG / 90s
progressive passes          →  PrgP; per-90 = PrgP / 90s
progressive carries         →  PrgC; per-90 = PrgC / 90s
progressive runs received   →  PrgR; per-90 = PrgR / 90s
pressures                   →  No direct "pressures" col in this dataset;
                               use Tkl (tackles attempted) as defensive pressure proxy
tackles                     →  Tkl; per-90 = Tkl / 90s
interceptions               →  Int; per-90 = Int / 90s
key passes                  →  KP; per-90 = KP / 90s
shot creating actions       →  SCA; per-90 = SCA90 (already per-90 in source)
goal creating actions       →  GCA; per-90 = GCA90 (already per-90 in source)
touches                     →  Touches; per-90 = Touches / 90s
carries                     →  Carries; per-90 = Carries / 90s

GK-specific (separate feature set):
  goals allowed per-90      →  GA90
  save percentage           →  Save%
  post-shot xG diff         →  PSxG+/-  (divided by 90s for per-90)
  OPA (out-of-pen-area acts)→  #OPA/90 (already per-90)
  avg dist of def actions   →  AvgDist
  stop%                     →  Stp%
  clean sheet %             →  CS%

age                         →  age (TM-derived; FBref Age as fallback)
minutes_played              →  Min
league_tier                 →  derived from Comp: top-5 all = 1 (consistent dataset)
position_group              →  position_group (DF, MF, FW, GK)
nationality_top20           →  binary flag: nationality in top-20 nationalities by
                               mean market_value_in_eur
market value target         →  log1p(market_value_in_eur)
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT    = Path(__file__).resolve().parents[1]
DATA    = ROOT / "data/processed/merged_clean.csv"
OUT_DIR = ROOT / "data/processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Minimum minutes threshold — players with fewer minutes are excluded from
# feature sets to avoid noise from very small samples.
MIN_MINUTES = 90


def compute_per90(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add per-90-minute columns for all outfield counting stats.
    Uses 90s column (already computed by FBref = Min/90).
    Avoids div-by-zero by replacing 0 with NaN.
    """
    safe90 = df["90s"].replace(0, np.nan)

    # Per-90 stats
    df["gls_p90"]     = df["Gls"]    / safe90
    df["ast_p90"]     = df["Ast"]    / safe90
    df["xg_p90"]      = df["xG"]     / safe90
    df["xag_p90"]     = df["xAG"]    / safe90
    df["npxg_p90"]    = df["npxG"]   / safe90
    df["prgp_p90"]    = df["PrgP"]   / safe90
    df["prgc_p90"]    = df["PrgC"]   / safe90
    df["prgr_p90"]    = df["PrgR"]   / safe90
    df["tkl_p90"]     = df["Tkl"]    / safe90
    df["int_p90"]     = df["Int"]    / safe90
    df["kp_p90"]      = df["KP"]     / safe90
    df["touches_p90"] = df["Touches"] / safe90
    df["carries_p90"] = df["Carries"] / safe90
    # SCA90 and GCA90 are already per-90 in the source data
    df["sca90"]       = df["SCA90"].fillna(0)
    df["gca90"]       = df["GCA90"].fillna(0)

    return df


def scale_within_position(df: pd.DataFrame, feature_cols: list,
                           position_col: str = "position_group") -> pd.DataFrame:
    """
    Apply StandardScaler independently within each position group.
    Returns a new DataFrame with scaled feature columns (suffix '_scaled').
    Scaling within groups prevents defensive players being penalised for
    low goal contributions vs attackers.
    """
    scaled_parts = []
    for group, sub in df.groupby(position_col):
        sub_copy = sub.copy()
        scaler = StandardScaler()
        sub_copy[feature_cols] = scaler.fit_transform(sub_copy[feature_cols].fillna(0))
        scaled_parts.append(sub_copy)
    return pd.concat(scaled_parts, axis=0).sort_index()


def build_clustering_outfield(df: pd.DataFrame) -> pd.DataFrame:
    """
    Outfield clustering features.
    Per-90 stats scaled within position group.
    Returns DataFrame indexed by row, with identity cols + scaled features.
    """
    outfield = df[df["position_group"].isin(["DF", "MF", "FW"])].copy()

    feature_cols = [
        "gls_p90", "ast_p90", "xg_p90", "xag_p90",
        "prgc_p90", "prgp_p90", "prgr_p90",
        "tkl_p90", "int_p90",
        "kp_p90", "sca90", "gca90",
        "touches_p90", "carries_p90",
    ]

    scaled = scale_within_position(outfield, feature_cols)

    id_cols = ["Player", "Squad", "age", "position_group", "league_name",
               "market_value_in_eur", "Min"]
    id_cols = [c for c in id_cols if c in scaled.columns]
    return scaled[id_cols + feature_cols].reset_index(drop=True)


def build_clustering_gk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Goalkeeper clustering features.
    GK-specific stats only, scaled as a single group.
    """
    gk = df[df["position_group"] == "GK"].copy()

    # Ensure numeric
    gk_stat_cols = ["GA90", "Save%", "PSxG+/-", "#OPA/90", "AvgDist", "Stp%", "CS%"]
    for c in gk_stat_cols:
        if c in gk.columns:
            gk[c] = pd.to_numeric(gk[c], errors="coerce")

    # PSxG+/- per 90 (it's a cumulative stat — divide by 90s)
    safe90 = gk["90s"].replace(0, np.nan)
    gk["psxg_diff_p90"] = gk["PSxG+/-"] / safe90

    feature_cols = ["GA90", "Save%", "psxg_diff_p90",
                    "#OPA/90", "AvgDist", "Stp%", "CS%"]
    feature_cols = [c for c in feature_cols if c in gk.columns]

    scaler = StandardScaler()
    gk[feature_cols] = scaler.fit_transform(gk[feature_cols].fillna(0))

    id_cols = ["Player", "Squad", "age", "position_group", "league_name",
               "market_value_in_eur", "Min"]
    id_cols = [c for c in id_cols if c in gk.columns]
    return gk[id_cols + feature_cols].reset_index(drop=True)


def compute_nationality_flag(df: pd.DataFrame) -> pd.Series:
    """
    Compute binary flag: 1 if player's nationality is in the top-20
    nationalities by mean market_value_in_eur.
    Computed directly from the data (no hardcoded nationality list).
    Nationality column: 'nationality' (from TM country_of_citizenship).
    """
    # Some rows have FBref Nation (e.g. "eng ENG") — use TM nationality (full country name)
    nation_col = "nationality"
    mv_by_nation = (
        df.groupby(nation_col)["market_value_in_eur"]
          .mean()
          .dropna()
          .sort_values(ascending=False)
    )
    top20_nations = set(mv_by_nation.head(20).index.tolist())
    print(f"  Top-20 nationalities by mean market value: {sorted(top20_nations)}")
    return df[nation_col].isin(top20_nations).astype(int)


def build_regression_features(df: pd.DataFrame,
                               cluster_feats: pd.DataFrame) -> pd.DataFrame:
    """
    Regression features = clustering features + age + league_tier +
    position_group (one-hot) + minutes_played + nationality_top20.
    Target: log1p(market_value_in_eur).

    Only includes rows where market_value_in_eur is not null.
    """
    # Start from the outfield clustering features (already scaled per-90s)
    # Re-join with full df to get extra columns
    reg = cluster_feats.copy()

    # Merge back nationality and league info
    id_merge = df[["Player", "Squad", "nationality", "Comp",
                   "market_value_in_eur", "Min", "age"]].copy()
    reg = reg.merge(id_merge, on=["Player", "Squad", "age"], how="left",
                    suffixes=("", "_drop"))
    drop_cols = [c for c in reg.columns if c.endswith("_drop")]
    reg = reg.drop(columns=drop_cols)

    # Filter to rows with a market value
    reg = reg[reg["market_value_in_eur"].notna()].copy()

    # Target variable: log1p(market_value_in_eur)
    reg["target_log_mv"] = np.log1p(reg["market_value_in_eur"])

    # league_tier: all 5 leagues in this dataset are top-5 → all = 1
    # Kept for model generalization (would be 2 for lower leagues)
    reg["league_tier"] = 1

    # nationality_top20 binary flag
    reg["nationality_top20"] = compute_nationality_flag(reg)

    # position_group one-hot (DF, MF, FW — no GK here)
    pos_dummies = pd.get_dummies(reg["position_group"], prefix="pos")
    reg = pd.concat([reg, pos_dummies], axis=1)

    # minutes_played (already have Min)
    reg = reg.rename(columns={"Min": "minutes_played"})

    return reg


def build_similarity_features(df: pd.DataFrame,
                               cluster_feats_outfield: pd.DataFrame,
                               cluster_feats_gk: pd.DataFrame) -> pd.DataFrame:
    """
    Similarity features = clustering per-90 features + age + position_group.
    No league_tier, no nationality. Covers both outfield AND GK.
    """
    # Outfield
    out_cols = [c for c in cluster_feats_outfield.columns
                if c not in ["market_value_in_eur"]]
    sim_out = cluster_feats_outfield[out_cols].copy()

    # GK — use GK-specific features
    gk_cols = [c for c in cluster_feats_gk.columns
               if c not in ["market_value_in_eur"]]
    sim_gk = cluster_feats_gk[gk_cols].copy()

    # Combine (outer concat — missing columns filled with 0)
    sim = pd.concat([sim_out, sim_gk], axis=0, ignore_index=True).fillna(0)

    # Position_group is already included via id_cols in cluster feature sets
    return sim


def main():
    print("=" * 60)
    print("SCRIPT 03 — Feature Engineering")
    print("=" * 60)

    print("\n[1/5] Loading merged_clean.csv ...")
    df = pd.read_csv(DATA, low_memory=False)
    print(f"  Rows: {len(df)}")

    # Ensure numeric
    num_cols = [
        "90s", "Min", "Gls", "Ast", "xG", "xAG", "npxG",
        "PrgP", "PrgC", "PrgR", "Tkl", "Int", "KP",
        "SCA90", "GCA90", "Touches", "Carries",
        "GA90", "Save%", "PSxG+/-", "#OPA/90", "AvgDist", "Stp%", "CS%",
        "age", "market_value_in_eur",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Filter to minimum minutes
    df = df[df["Min"] >= MIN_MINUTES].copy()
    print(f"  After {MIN_MINUTES}-min filter: {len(df)} rows")

    # ------------------------------------------------------------------
    # 2. Per-90 stats
    # ------------------------------------------------------------------
    print("\n[2/5] Computing per-90 stats ...")
    df = compute_per90(df)

    # ------------------------------------------------------------------
    # 3. Clustering feature sets
    # ------------------------------------------------------------------
    print("\n[3/5] Building clustering feature sets ...")
    clust_out = build_clustering_outfield(df)
    clust_gk  = build_clustering_gk(df)

    # Combine into one file with position_group to distinguish GK vs outfield
    clustering_all = pd.concat([clust_out, clust_gk], axis=0, ignore_index=True).fillna(0)
    clustering_all.to_csv(OUT_DIR / "clustering_features.csv", index=False)
    print(f"  clustering_features.csv: {len(clustering_all)} rows")
    print(f"  Outfield: {len(clust_out)}, GK: {len(clust_gk)}")

    # ------------------------------------------------------------------
    # 4. Regression feature set
    # ------------------------------------------------------------------
    print("\n[4/5] Building regression feature set ...")
    reg_df = build_regression_features(df, clust_out)
    reg_df.to_csv(OUT_DIR / "regression_features.csv", index=False)
    print(f"  regression_features.csv: {len(reg_df)} rows")
    print(f"  Feature columns: {[c for c in reg_df.columns if c not in ['Player','Squad','market_value_in_eur','target_log_mv','nationality','Comp','league_name']]}")

    # ------------------------------------------------------------------
    # 5. Similarity feature set
    # ------------------------------------------------------------------
    print("\n[5/5] Building similarity feature set ...")
    sim_df = build_similarity_features(df, clust_out, clust_gk)
    sim_df.to_csv(OUT_DIR / "similarity_features.csv", index=False)
    print(f"  similarity_features.csv: {len(sim_df)} rows")

    print("\n✓ All feature sets saved to data/processed/")
    print(f"  Clustering:  {len(clustering_all)} rows "
          f"({len(clust_out)} outfield, {len(clust_gk)} GK)")
    print(f"  Regression:  {len(reg_df)} rows (market value available)")
    print(f"  Similarity:  {len(sim_df)} rows (all positions)")


if __name__ == "__main__":
    main()
