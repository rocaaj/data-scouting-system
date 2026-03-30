"""
scripts/05_regression.py
=========================
Regression pipeline to predict log1p(market_value_in_eur).

Models:
  1. Ridge Regression (baseline)
  2. Random Forest
  3. XGBoost (primary) — tuned with RandomizedSearchCV

Evaluation: RMSE, MAE, R² on log scale AND original scale (expm1 back-transform).
SHAP analysis on XGBoost: beeswarm, bar plot, waterfall plots for 3 representative players.

Outputs:
  output/regression/results_table.csv
  output/regression/xgboost_model.pkl
  output/regression/predictions.csv
  output/regression/<various SHAP plots>.png
"""

from pathlib import Path
import pickle
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT     = Path(__file__).resolve().parents[1]
DATA     = ROOT / "data/processed/regression_features.csv"
OUT_DIR  = ROOT / "output/regression"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def save(fig, name: str):
    path = OUT_DIR / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}")


def evaluate(y_true_log, y_pred_log, label: str) -> dict:
    """
    Compute RMSE, MAE, R² on log scale and original (euro) scale.
    """
    # Log scale
    rmse_log = np.sqrt(mean_squared_error(y_true_log, y_pred_log))
    mae_log  = mean_absolute_error(y_true_log, y_pred_log)
    r2_log   = r2_score(y_true_log, y_pred_log)

    # Original scale (expm1 back-transform)
    y_true_orig = np.expm1(y_true_log)
    y_pred_orig = np.expm1(y_pred_log)
    rmse_orig = np.sqrt(mean_squared_error(y_true_orig, y_pred_orig))
    mae_orig  = mean_absolute_error(y_true_orig, y_pred_orig)
    r2_orig   = r2_score(y_true_orig, y_pred_orig)

    print(f"\n  {label}")
    print(f"    Log scale:  RMSE={rmse_log:.4f}  MAE={mae_log:.4f}  R²={r2_log:.4f}")
    print(f"    Orig scale: RMSE=€{rmse_orig/1e6:.2f}M  "
          f"MAE=€{mae_orig/1e6:.2f}M  R²={r2_orig:.4f}")

    return {
        "model": label,
        "rmse_log": round(rmse_log, 4),
        "mae_log":  round(mae_log, 4),
        "r2_log":   round(r2_log, 4),
        "rmse_eur_M": round(rmse_orig / 1e6, 2),
        "mae_eur_M":  round(mae_orig  / 1e6, 2),
        "r2_eur":   round(r2_orig, 4),
    }


def main():
    print("=" * 60)
    print("SCRIPT 05 — Regression")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print("\n[1/7] Loading regression_features.csv ...")
    df = pd.read_csv(DATA, low_memory=False)
    print(f"  Rows: {len(df)}")

    # Identity columns (not features)
    id_cols    = ["Player", "Squad", "position_group", "nationality",
                  "Comp", "league_name", "market_value_in_eur"]
    target_col = "target_log_mv"

    # Feature columns: everything numeric except identity + target + market value
    drop_from_features = set(id_cols + [target_col, "market_value_in_eur"])
    feature_cols = [c for c in df.columns
                    if c not in drop_from_features
                    and pd.api.types.is_numeric_dtype(df[c])]
    print(f"  Features ({len(feature_cols)}): {feature_cols}")

    X = df[feature_cols].fillna(0).values
    y = df[target_col].values

    # ------------------------------------------------------------------
    # 2. Train/test split — stratified by position_group
    # ------------------------------------------------------------------
    print("\n[2/7] Train/test split (80/20, stratified by position_group) ...")
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index,
        test_size=0.2, random_state=SEED,
        stratify=df["position_group"].values,
    )
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    # Keep test set player info for predictions CSV
    test_info = df.loc[idx_test, ["Player", "Squad", "market_value_in_eur"]].copy()

    # ------------------------------------------------------------------
    # 3. Ridge Regression (baseline)
    # ------------------------------------------------------------------
    print("\n[3/7] Fitting Ridge Regression ...")
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    ridge = Ridge(alpha=10.0, random_state=SEED)
    ridge.fit(X_train_sc, y_train)
    y_pred_ridge = ridge.predict(X_test_sc)
    ridge_metrics = evaluate(y_test, y_pred_ridge, "Ridge Regression")

    # ------------------------------------------------------------------
    # 4. Random Forest
    # ------------------------------------------------------------------
    print("\n[4/7] Fitting Random Forest ...")
    rf = RandomForestRegressor(n_estimators=200, max_depth=None,
                               min_samples_leaf=5, random_state=SEED,
                               n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    rf_metrics = evaluate(y_test, y_pred_rf, "Random Forest")

    # ------------------------------------------------------------------
    # 5. XGBoost — with RandomizedSearchCV
    # ------------------------------------------------------------------
    print("\n[5/7] Tuning XGBoost with RandomizedSearchCV (50 iters, cv=5) ...")
    xgb_param_grid = {
        "n_estimators":    [100, 200, 300, 500],
        "max_depth":       [3, 4, 5, 6, 7],
        "learning_rate":   [0.01, 0.05, 0.1, 0.15, 0.2],
        "subsample":       [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree":[0.5, 0.6, 0.7, 0.8, 1.0],
        "min_child_weight":[1, 3, 5],
        "reg_alpha":       [0, 0.1, 0.5],
        "reg_lambda":      [1, 2, 5],
    }
    xgb_base = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=SEED,
        verbosity=0,
        n_jobs=-1,
    )
    rscv = RandomizedSearchCV(
        xgb_base,
        xgb_param_grid,
        n_iter=50,
        cv=5,
        scoring="neg_root_mean_squared_error",
        random_state=SEED,
        n_jobs=-1,
        verbose=0,
    )
    rscv.fit(X_train, y_train)
    best_params = rscv.best_params_
    print(f"  Best params: {best_params}")

    # Refit best model on full training set
    xgb_final = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=SEED,
        verbosity=0,
        **best_params,
    )
    xgb_final.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  verbose=False)
    y_pred_xgb = xgb_final.predict(X_test)
    xgb_metrics = evaluate(y_test, y_pred_xgb, "XGBoost (tuned)")

    # ------------------------------------------------------------------
    # 6. Save results table
    # ------------------------------------------------------------------
    print("\n[6/7] Saving outputs ...")
    results = pd.DataFrame([ridge_metrics, rf_metrics, xgb_metrics])
    results.to_csv(OUT_DIR / "results_table.csv", index=False)
    print(f"  results_table.csv saved")
    print("\n  Model comparison:")
    print(results.to_string(index=False))

    # Predictions CSV
    pred_df = test_info.copy()
    pred_df["predicted_log"] = y_pred_xgb
    pred_df["actual_value"]  = np.expm1(y_test)
    pred_df["predicted_value"] = np.expm1(y_pred_xgb)
    pred_df["residual"] = pred_df["actual_value"] - pred_df["predicted_value"]
    pred_df["pred_vs_actual_ratio"] = pred_df["predicted_value"] / pred_df["actual_value"].replace(0, np.nan)
    pred_df.to_csv(OUT_DIR / "predictions.csv", index=False)
    print(f"  predictions.csv: {len(pred_df)} rows")

    # Save XGBoost model
    with open(OUT_DIR / "xgboost_model.pkl", "wb") as f:
        pickle.dump(xgb_final, f)
    print(f"  xgboost_model.pkl saved")

    # Feature importance plot
    fig, ax = plt.subplots(figsize=(10, 7))
    imp = pd.Series(xgb_final.feature_importances_, index=feature_cols)
    imp.sort_values().plot(kind="barh", ax=ax, color="#4878d0")
    ax.set_title("XGBoost Feature Importances (gain)", fontsize=13)
    ax.set_xlabel("Importance Score")
    save(fig, "xgboost_feature_importance.png")

    # Actual vs Predicted scatter
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(np.expm1(y_test)/1e6, np.expm1(y_pred_xgb)/1e6,
               alpha=0.4, s=15, color="#ee854a")
    lims = [0, max(np.expm1(y_test).max(), np.expm1(y_pred_xgb).max())/1e6]
    ax.plot(lims, lims, "k--", linewidth=1, label="Perfect prediction")
    ax.set_xlabel("Actual Market Value (€M)")
    ax.set_ylabel("Predicted Market Value (€M)")
    ax.set_title(f"XGBoost: Actual vs Predicted (R²={xgb_metrics['r2_eur']:.3f})")
    ax.legend()
    save(fig, "xgboost_actual_vs_predicted.png")

    # ------------------------------------------------------------------
    # 7. SHAP Analysis
    # ------------------------------------------------------------------
    print("\n[7/7] Computing SHAP values ...")
    # XGBoost 3.x + SHAP compatibility: use the underlying booster object
    # and pass DMatrix data to TreeExplainer.
    X_test_df  = pd.DataFrame(X_test.astype(float), columns=feature_cols)
    booster = xgb_final.get_booster()
    explainer   = shap.TreeExplainer(booster)
    shap_values = explainer(X_test_df)

    # 7a. Beeswarm summary plot
    fig = plt.figure(figsize=(12, 8))
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    plt.title("SHAP Beeswarm — XGBoost Market Value Model", fontsize=13)
    plt.tight_layout()
    save(fig, "shap_beeswarm.png")

    # 7b. Bar plot of mean |SHAP|
    fig = plt.figure(figsize=(10, 7))
    shap.plots.bar(shap_values, max_display=15, show=False)
    plt.title("SHAP Mean |SHAP| — Feature Importance", fontsize=13)
    plt.tight_layout()
    save(fig, "shap_bar.png")

    # 7c. Waterfall plots for 3 representative players
    # High-value player (actual > 50M)
    # Mid-value player (actual 5M–20M)
    # Undervalued player (predicted > actual by >30%)
    pred_df_reset = pred_df.reset_index(drop=True)

    high_val_idx = pred_df_reset[pred_df_reset["actual_value"] >= 50e6].index.tolist()
    mid_val_idx  = pred_df_reset[
        (pred_df_reset["actual_value"] >= 5e6) &
        (pred_df_reset["actual_value"] < 20e6)
    ].index.tolist()
    underval_idx = pred_df_reset[
        (pred_df_reset["pred_vs_actual_ratio"] > 1.3) &
        (pred_df_reset["actual_value"] < 20e6)
    ].index.tolist()

    def waterfall_for(idx_list: list, label: str, fname: str):
        """Plot waterfall for the first matching player."""
        if not idx_list:
            print(f"  No {label} player found, skipping waterfall.")
            return
        i = idx_list[0]
        player = pred_df_reset.loc[i, "Player"]
        actual = pred_df_reset.loc[i, "actual_value"] / 1e6
        pred   = pred_df_reset.loc[i, "predicted_value"] / 1e6
        print(f"  Waterfall ({label}): {player}  "
              f"actual=€{actual:.1f}M  predicted=€{pred:.1f}M")
        fig = plt.figure(figsize=(12, 7))
        shap.plots.waterfall(shap_values[i], max_display=12, show=False)
        plt.title(f"SHAP Waterfall — {player} ({label})\n"
                  f"Actual: €{actual:.1f}M  |  Predicted: €{pred:.1f}M",
                  fontsize=11)
        plt.tight_layout()
        save(fig, fname)

    waterfall_for(high_val_idx, "high-value",   "shap_waterfall_high_value.png")
    waterfall_for(mid_val_idx,  "mid-value",    "shap_waterfall_mid_value.png")
    waterfall_for(underval_idx, "undervalued",  "shap_waterfall_undervalued.png")

    print("\n✓ Script 05 complete.")
    print(f"  Best model: XGBoost  R²(log)={xgb_metrics['r2_log']:.4f}  "
          f"R²(€)={xgb_metrics['r2_eur']:.4f}")


if __name__ == "__main__":
    main()
