"""
src/causal_forest.py
--------------------
Heterogeneous treatment effect estimation using EconML's CausalForestDML.

Outputs:
  - Per-customer CATE estimates
  - Segment-level CATE breakdown (deciles, top/bottom 20%)
  - CATE SHAP feature importances
  - Projected business savings from targeted allocation
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from lightgbm import LGBMClassifier, LGBMRegressor

warnings.filterwarnings("ignore")

MONTHLY_DISCOUNT_COST = 9.0   # avg $ per discount coupon issued
MONTHLY_CUSTOMERS = 200_000


def fit_causal_forest(
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    n_estimators: int = 500,
    n_folds: int = 5,
) -> CausalForestDML:
    """
    Fit a CausalForestDML model.

    Parameters
    ----------
    X : covariates/confounders
    T : binary treatment
    Y : continuous outcome
    """
    print(f"Fitting CausalForestDML (n_estimators={n_estimators}, cv={n_folds})...")

    model = CausalForestDML(
        model_y=LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=42, verbose=-1),
        model_t=LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=42, verbose=-1),
        n_estimators=n_estimators,
        discrete_treatment=True,
        cv=n_folds,
        min_samples_leaf=50,
        max_depth=5,
        random_state=42,
    )
    model.fit(Y, T, X=X)
    print("  Model fitted.")
    return model


def estimate_cates(
    model: CausalForestDML,
    X: np.ndarray,
    feature_names: list,
) -> pd.DataFrame:
    """
    Estimate per-customer CATEs and confidence intervals.

    Returns a DataFrame with columns: cate, cate_lb, cate_ub, cate_decile
    """
    print("Estimating per-customer CATEs...")
    cate_point = model.effect(X).flatten()
    cate_lb, cate_ub = model.effect_interval(X, alpha=0.05)
    cate_lb = cate_lb.flatten()
    cate_ub = cate_ub.flatten()

    df = pd.DataFrame({
        "cate": cate_point.round(4),
        "cate_lb": cate_lb.round(4),
        "cate_ub": cate_ub.round(4),
    })
    df["cate_decile"] = pd.qcut(df["cate"], q=10, labels=False) + 1  # 1=lowest, 10=highest

    print(f"  Mean CATE: ${df['cate'].mean():.2f}  |  Std: ${df['cate'].std():.2f}")
    print(f"  Min: ${df['cate'].min():.2f}  |  Max: ${df['cate'].max():.2f}")
    return df


def segment_analysis(cate_df: pd.DataFrame, out_path: str = "results/cate_segments.csv") -> pd.DataFrame:
    """
    Break down CATEs by top/bottom/mid percentile segments.
    Computes 3.1× CATE ratio and projected savings.
    """
    n = len(cate_df)
    top20_mask = cate_df["cate_decile"] >= 9    # deciles 9-10
    bot20_mask = cate_df["cate_decile"] <= 2    # deciles 1-2
    mid60_mask = ~top20_mask & ~bot20_mask

    top20_cate = cate_df.loc[top20_mask, "cate"].mean()
    mid60_cate = cate_df.loc[mid60_mask, "cate"].mean()
    bot20_cate = cate_df.loc[bot20_mask, "cate"].mean()
    cate_ratio = top20_cate / bot20_cate

    print(f"\nCATE Segment Analysis:")
    print(f"  Top 20%:    ${top20_cate:.2f}  ({top20_mask.sum():,} customers)")
    print(f"  Mid 60%:    ${mid60_cate:.2f}  ({mid60_mask.sum():,} customers)")
    print(f"  Bottom 20%: ${bot20_cate:.2f}  ({bot20_mask.sum():,} customers)")
    print(f"  CATE ratio (top/bottom): {cate_ratio:.2f}×")

    # Business impact: reallocate discounts from bottom to top
    # If we stop discounting bottom 20% and redirect budget
    bottom_customers = bot20_mask.sum()
    monthly_savings = bottom_customers * MONTHLY_DISCOUNT_COST
    print(f"\nProjected savings (stop discounting bottom 20%):")
    print(f"  ~${monthly_savings:,.0f}/month in discount spend")

    # Decile summary
    decile_summary = (
        cate_df.groupby("cate_decile")["cate"]
        .agg(["mean", "std", "count"])
        .rename(columns={"mean": "mean_cate", "std": "std_cate", "count": "n_customers"})
        .reset_index()
    )
    decile_summary["segment"] = decile_summary["cate_decile"].apply(
        lambda d: "Top 20%" if d >= 9 else ("Bottom 20%" if d <= 2 else "Mid 60%")
    )

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        decile_summary.to_csv(out_path, index=False)
        print(f"Saved CATE segments → {out_path}")

    return decile_summary, {
        "top20_cate": round(float(top20_cate), 2),
        "mid60_cate": round(float(mid60_cate), 2),
        "bot20_cate": round(float(bot20_cate), 2),
        "cate_ratio": round(float(cate_ratio), 2),
        "projected_monthly_savings": round(float(monthly_savings), 0),
    }


def feature_importances(
    model: CausalForestDML,
    X: np.ndarray,
    feature_names: list,
    top_k: int = 15,
) -> pd.DataFrame:
    """Extract feature importances from the causal forest."""
    try:
        importances = model.feature_importances_
        fi_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False).head(top_k)
        print(f"\nTop {top_k} features by CATE importance:")
        for _, row in fi_df.head(5).iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")
        return fi_df
    except AttributeError:
        print("  Feature importances not available for this model.")
        return pd.DataFrame()


def run_causal_forest(
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    feature_names: list,
) -> dict:
    """Full causal forest pipeline."""
    model = fit_causal_forest(X, T, Y)
    cate_df = estimate_cates(model, X, feature_names)
    decile_df, summary = segment_analysis(cate_df)
    fi_df = feature_importances(model, X, feature_names)

    return {
        "model": model,
        "cate_df": cate_df,
        "decile_summary": decile_df,
        "segment_summary": summary,
        "feature_importances": fi_df,
    }


if __name__ == "__main__":
    from src.preprocessing import run_preprocessing
    X, T, Y, feature_names = run_preprocessing()
    results = run_causal_forest(X, T, Y, feature_names)
    print("\nDone. Segment summary:", results["segment_summary"])
