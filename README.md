# Player Recruitment & Replacement Value Model

**DSBA 6156 — Applied Machine Learning | Final Project**

A 3-stage ML pipeline that helps football clubs identify recruitment targets and quantify replacement value using **clustering → market value regression → cosine similarity ranking**.

---

## Dataset Sources

| Source | Location | Description |
|--------|----------|-------------|
| Transfermarkt | `data/transfer_mkt/` | Player metadata, market values, club info (33,789 players) |
| FBref 2024-25 | `data/player_stats/players_data-2024_2025.csv` | Season stats for top-5 leagues (2,854 player-club rows, 267 columns) |

The two sources are joined via fuzzy name+club matching (threshold 85, rapidfuzz token_sort_ratio). Final merged dataset: **2,521 players**, **88.3% match rate**.

---

## How to Run

Install dependencies first:

```bash
pip install -r requirements.txt
```

Run scripts in order from the project root:

```bash
python scripts/01_merge_and_clean.py
python scripts/02_eda.py
python scripts/03_feature_engineering.py
python scripts/04_clustering.py
python scripts/05_regression.py
python scripts/06_similarity.py
```

Each script prints progress statements and reports at the end.

---

## Script Descriptions

| Script | Purpose | Key Output |
|--------|---------|------------|
| `01_merge_and_clean.py` | Fuzzy-merges TM + FBref; normalizes club names via alias dict; flags low-confidence matches | `data/processed/merged_clean.csv` |
| `02_eda.py` | 14 EDA plots: distributions, correlations, position/league breakdowns | `output/eda/*.png` |
| `03_feature_engineering.py` | Builds 3 feature sets (per-90, scaled within position group) | `data/processed/{clustering,regression,similarity}_features.csv` |
| `04_clustering.py` | KMeans on full scaled features; K chosen by silhouette (min K=5 for outfield); t-SNE + PCA-3D visualizations | `data/processed/clustered_players.csv` |
| `05_regression.py` | Ridge / Random Forest / XGBoost to predict log(market value); SHAP analysis | `output/regression/` |
| `06_similarity.py` | Cosine similarity matrix; `get_replacements()` function; 3 showcase queries | `output/similarity/` |

---

## Output Descriptions

```
output/
├── eda/                 14 exploratory plots (distributions, heatmaps, boxplots)
├── clustering/          Diagnostic curves (elbow/silhouette/DB), t-SNE, PCA-3D, cluster sizes
├── regression/          Model comparison table, predictions, SHAP beeswarm/bar/waterfall
└── similarity/          similarity_results_showcase.csv (30 replacement candidates)

data/processed/
├── merged_raw.csv           All fuzzy matches >= threshold 85
├── low_confidence_matches.csv   Matches scoring 85–91 for manual review
├── merged_clean.csv         Final cleaned merged dataset (2,521 rows)
├── clustering_features.csv  Scaled per-90 features for clustering
├── regression_features.csv  Features + target for market value regression
├── similarity_features.csv  Features for cosine similarity
├── clustered_players.csv    All players with cluster_id + cluster_label
├── cluster_profiles.csv     Centroid stats per cluster
└── similarity_matrix.npy    2035×2035 cosine similarity matrix
```

---

## Key Findings (Placeholder)

### Data & Matching
- 88.3% match rate between FBref stats and Transfermarkt market values
- 95 low-confidence matches (scores 85–91) flagged for review
- Market values span €25K–€200M (median €5M); log-normal distribution

### Clustering
- **Outfield (K=5, silhouette=0.15):** Low silhouette reflects the continuous nature of player performance — clusters are meaningful archetypes rather than tight statistical groups
  - Cluster 0: Defensive/low-output players (n=755)
  - Cluster 1: Clinical attackers / high xG (n=193)
  - Cluster 2: Progressive carriers / high touches (n=384)
  - Cluster 3: Creative playmakers / high assists + SCA (n=239)
  - Cluster 4: Balanced midfield contributors (n=464)
- **GK (K=4, silhouette=0.28):** Better-defined clusters — shot-stoppers vs sweeper-keepers

### Regression (Market Value Prediction)
| Model | R² (log) | R² (€) | RMSE (€M) |
|-------|---------|--------|----------|
| Ridge | 0.433 | 0.475 | €14.5M |
| Random Forest | 0.447 | 0.365 | €16.0M |
| **XGBoost** | **0.478** | **0.406** | **€15.5M** |

- Top SHAP features: `age`, `minutes_played`, `xg_p90`, `gls_p90`, `prgp_p90`
- R² ~0.48 is reasonable given market value depends on many unobserved factors (contract length, brand value, injury history) not present in performance stats alone

### Similarity (Replacement Candidates)
- Erling Haaland best replacement by profile: Ermedin Demirović (sim=0.96, €22M)
- Luka Modrić best replacement by profile: Hakan Çalhanoğlu (sim=0.95, €22M)
- Cosine similarity works well within same cluster; cross-cluster search available via `same_cluster=False`

---

## Architecture

```
TM players.csv + FBref stats
         ↓
  01_merge_and_clean  (fuzzy join, 88.3% match rate)
         ↓
  02_eda              (14 exploratory plots)
         ↓
  03_feature_engineering
    ├── clustering_features.csv  (per-90, scaled within position)
    ├── regression_features.csv  (+ age, league, nationality, position OH)
    └── similarity_features.csv  (+ age, position)
         ↓
  04_clustering ──────────────────→ clustered_players.csv (K=5 outfield, K=4 GK)
         ↓
  05_regression ──────────────────→ predicted market values (R²=0.48)
         ↓
  06_similarity ──────────────────→ replacement candidates (cosine sim)
```
