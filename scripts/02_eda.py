"""
scripts/02_eda.py
=================
Exploratory Data Analysis on data/processed/merged_clean.csv.
Saves all plots to output/eda/.

Plots produced:
  01_age_distribution.png
  02_market_value_raw.png
  03_market_value_log.png
  04_goals_distribution.png
  05_assists_distribution.png
  06_xg_distribution.png
  07_xag_distribution.png
  08_progressive_carries_passes.png
  09_pressures_tackles_interceptions.png   (uses Tkl, Int as pressure proxies)
  10_correlation_heatmap.png
  11_position_breakdown.png
  12_missing_value_heatmap.png
  13_market_value_by_position.png
  14_market_value_by_league.png
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT    = Path(__file__).resolve().parents[1]
DATA    = ROOT / "data/processed/merged_clean.csv"
OUT_DIR = ROOT / "output/eda"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
FIGSIZE = (10, 6)


def save(fig, name: str):
    """Save figure and close it."""
    path = OUT_DIR / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}")


def main():
    print("=" * 60)
    print("SCRIPT 02 — EDA")
    print("=" * 60)

    print("\n[1/3] Loading merged_clean.csv ...")
    df = pd.read_csv(DATA)
    print(f"  Rows: {len(df)}, Columns: {len(df.columns)}")

    # Ensure numeric types
    numeric_cols = [
        "age", "market_value_in_eur", "Min", "90s",
        "Gls", "Ast", "xG", "xAG", "npxG", "PrgC", "PrgP", "PrgR",
        "Tkl", "TklW", "Int", "SCA", "GCA", "SCA90", "GCA90",
        "KP", "Touches", "Carries",
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Filter to players with at least 90 minutes (reduce noise in distributions)
    df_active = df[df["Min"] >= 90].copy()
    print(f"  Players with >= 90 minutes: {len(df_active)}")

    # Per-90 helpers for outfield (avoid div-by-zero)
    df_active["90s_safe"] = df_active["90s"].replace(0, np.nan)
    df_active["gls_p90"]   = df_active["Gls"] / df_active["90s_safe"]
    df_active["ast_p90"]   = df_active["Ast"] / df_active["90s_safe"]
    df_active["xg_p90"]    = df_active["xG"]  / df_active["90s_safe"]
    df_active["xag_p90"]   = df_active["xAG"] / df_active["90s_safe"]
    df_active["prgc_p90"]  = df_active["PrgC"] / df_active["90s_safe"]
    df_active["prgp_p90"]  = df_active["PrgP"] / df_active["90s_safe"]
    df_active["tkl_p90"]   = df_active["Tkl"]  / df_active["90s_safe"]
    df_active["int_p90"]   = df_active["Int"]  / df_active["90s_safe"]

    print("\n[2/3] Generating plots ...")

    # -----------------------------------------------------------------------
    # 1. Age distribution
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.hist(df_active["age"].dropna(), bins=25, color="#4878d0", edgecolor="white")
    ax.set_title("Age Distribution (players with ≥90 min)", fontsize=14)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Count")
    ax.axvline(df_active["age"].median(), color="red", linestyle="--",
               label=f'Median: {df_active["age"].median():.1f}')
    ax.legend()
    save(fig, "01_age_distribution.png")

    # -----------------------------------------------------------------------
    # 2. Market value — raw
    # -----------------------------------------------------------------------
    mv = df_active["market_value_in_eur"].dropna()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.hist(mv / 1e6, bins=50, color="#ee854a", edgecolor="white")
    ax.set_title("Market Value Distribution (raw, €M)", fontsize=14)
    ax.set_xlabel("Market Value (€M)")
    ax.set_ylabel("Count")
    save(fig, "02_market_value_raw.png")

    # -----------------------------------------------------------------------
    # 3. Market value — log-transformed
    # -----------------------------------------------------------------------
    mv_log = np.log1p(mv)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.hist(mv_log, bins=40, color="#6acc65", edgecolor="white")
    ax.set_title("Market Value Distribution (log1p-transformed)", fontsize=14)
    ax.set_xlabel("log1p(Market Value €)")
    ax.set_ylabel("Count")
    save(fig, "03_market_value_log.png")

    # -----------------------------------------------------------------------
    # 4–5. Goals and assists per-90
    # -----------------------------------------------------------------------
    for col, label, fname in [
        ("gls_p90", "Goals per 90", "04_goals_distribution.png"),
        ("ast_p90", "Assists per 90", "05_assists_distribution.png"),
    ]:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        data = df_active[df_active["position_group"] != "GK"][col].dropna()
        data = data[data <= data.quantile(0.99)]  # clip extreme outliers for viz
        ax.hist(data, bins=40, color="#956cb4", edgecolor="white")
        ax.set_title(f"{label} Distribution (outfield, ≥90 min)", fontsize=14)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
        save(fig, fname)

    # -----------------------------------------------------------------------
    # 6–7. xG and xAG per-90
    # -----------------------------------------------------------------------
    for col, label, fname in [
        ("xg_p90",  "xG per 90",  "06_xg_distribution.png"),
        ("xag_p90", "xAG per 90", "07_xag_distribution.png"),
    ]:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        data = df_active[df_active["position_group"] != "GK"][col].dropna()
        data = data[data <= data.quantile(0.99)]
        ax.hist(data, bins=40, color="#8c613c", edgecolor="white")
        ax.set_title(f"{label} Distribution (outfield, ≥90 min)", fontsize=14)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
        save(fig, fname)

    # -----------------------------------------------------------------------
    # 8. Progressive carries and passes per-90
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, label in zip(
        axes,
        ["prgc_p90", "prgp_p90"],
        ["Progressive Carries per 90", "Progressive Passes per 90"]
    ):
        data = df_active[df_active["position_group"] != "GK"][col].dropna()
        data = data[data <= data.quantile(0.99)]
        ax.hist(data, bins=40, color="#dc7ec0", edgecolor="white")
        ax.set_title(label, fontsize=12)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
    fig.suptitle("Progressive Actions per 90 (outfield, ≥90 min)", fontsize=14)
    save(fig, "08_progressive_carries_passes.png")

    # -----------------------------------------------------------------------
    # 9. Tackles and interceptions per-90
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, label in zip(
        axes,
        ["tkl_p90", "int_p90"],
        ["Tackles per 90", "Interceptions per 90"]
    ):
        data = df_active[df_active["position_group"] != "GK"][col].dropna()
        data = data[data <= data.quantile(0.99)]
        ax.hist(data, bins=40, color="#d5bb67", edgecolor="white")
        ax.set_title(label, fontsize=12)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
    fig.suptitle("Defensive Actions per 90 (outfield, ≥90 min)", fontsize=14)
    save(fig, "09_pressures_tackles_interceptions.png")

    # -----------------------------------------------------------------------
    # 10. Correlation heatmap (performance features, outfield only)
    # -----------------------------------------------------------------------
    corr_cols = [
        "gls_p90", "ast_p90", "xg_p90", "xag_p90",
        "prgc_p90", "prgp_p90", "tkl_p90", "int_p90",
        "SCA90", "GCA90",
    ]
    corr_cols = [c for c in corr_cols if c in df_active.columns]
    outfield = df_active[df_active["position_group"] != "GK"][corr_cols].dropna()
    corr = outfield.corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
        vmin=-1, vmax=1, center=0, square=True, ax=ax,
        linewidths=0.5,
        xticklabels=corr_cols, yticklabels=corr_cols,
    )
    ax.set_title("Correlation Matrix — Per-90 Performance Features (Outfield)", fontsize=13)
    plt.xticks(rotation=45, ha="right")
    save(fig, "10_correlation_heatmap.png")

    # -----------------------------------------------------------------------
    # 11. Position breakdown bar chart
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    pos_counts = df_active["position_group"].value_counts()
    pos_counts.plot(kind="bar", ax=ax, color=["#4878d0", "#6acc65", "#ee854a", "#956cb4"],
                    edgecolor="white")
    ax.set_title("Player Count by Position Group", fontsize=14)
    ax.set_xlabel("Position Group")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0)
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                int(bar.get_height()), ha="center", va="bottom", fontsize=11)
    save(fig, "11_position_breakdown.png")

    # -----------------------------------------------------------------------
    # 12. Missing value heatmap
    # -----------------------------------------------------------------------
    key_cols = [
        "age", "market_value_in_eur", "Min", "90s",
        "Gls", "Ast", "xG", "xAG", "PrgC", "PrgP",
        "Tkl", "Int", "SCA", "GCA",
        "GA", "Saves", "Save%",
        "nationality", "foot", "height_in_cm",
    ]
    key_cols = [c for c in key_cols if c in df.columns]
    miss = df[key_cols].isnull().astype(int)
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(miss.T, cmap="YlOrRd", cbar_kws={"label": "Missing (1=yes)"},
                ax=ax, yticklabels=key_cols, xticklabels=False)
    ax.set_title("Missing Value Map (columns × players)", fontsize=13)
    ax.set_xlabel("Players (sorted by row index)")
    save(fig, "12_missing_value_heatmap.png")

    # -----------------------------------------------------------------------
    # 13. Market value by position (log scale)
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    mv_data = df_active[["position_group", "market_value_in_eur"]].dropna()
    order = mv_data.groupby("position_group")["market_value_in_eur"].median().sort_values(
        ascending=False).index
    sns.boxplot(data=mv_data, x="position_group", y="market_value_in_eur",
                order=order, ax=ax, palette="Set2")
    ax.set_yscale("log")
    ax.set_title("Market Value by Position Group (log scale)", fontsize=14)
    ax.set_xlabel("Position Group")
    ax.set_ylabel("Market Value (€, log scale)")
    save(fig, "13_market_value_by_position.png")

    # -----------------------------------------------------------------------
    # 14. Market value by league (log scale)
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6))
    mv_league = df_active[["league_name", "market_value_in_eur"]].dropna()
    order_l = mv_league.groupby("league_name")["market_value_in_eur"].median().sort_values(
        ascending=False).index
    sns.boxplot(data=mv_league, x="league_name", y="market_value_in_eur",
                order=order_l, ax=ax, palette="Set3")
    ax.set_yscale("log")
    ax.set_title("Market Value by League (log scale)", fontsize=14)
    ax.set_xlabel("League")
    ax.set_ylabel("Market Value (€, log scale)")
    plt.xticks(rotation=15)
    save(fig, "14_market_value_by_league.png")

    print("\n[3/3] EDA complete.")
    print(f"  All plots saved to: {OUT_DIR}")

    # Basic summary stats
    print("\n--- Key Stats Summary ---")
    print(df_active[["age", "market_value_in_eur", "Min"]].describe().to_string())


if __name__ == "__main__":
    main()
