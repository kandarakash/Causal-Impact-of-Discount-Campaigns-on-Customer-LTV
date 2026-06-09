"""
src/evaluation.py
-----------------
Evaluation metrics, CI computation, and final report generation.

Covers:
  - ATE recovery error (vs ground truth, for synthetic data)
  - CATE recovery metrics (R², Pearson ρ, RMSE vs true_cate)
  - Propensity score overlap diagnostics (positivity check)
  - Covariate balance (SMD pre/post IPW)
  - Final summary report (printed + saved as JSON)
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")

TRUE_ATE = 14.2  # known ground truth for synthetic dataset


# ── ATE Recovery ─────────────────────────────────────────────────────────────

def evaluate_ate(
    estimated_ate: float,
    ci_lower: float,
    ci_upper: float,
    true_ate: float = TRUE_ATE,
) -> dict:
    """
    Evaluate ATE estimation quality against known ground truth.
    Only valid for synthetic dataset (true_ate is known).
    """
    abs_error = abs(estimated_ate - true_ate)
    rel_error_pct = abs_error / true_ate * 100
    ci_covers_truth = ci_lower <= true_ate <= ci_upper
    ci_width = ci_upper - ci_lower

    result = {
        "estimated_ate": round(estimated_ate, 4),
        "true_ate": true_ate,
        "absolute_error": round(abs_error, 4),
        "relative_error_pct": round(rel_error_pct, 2),
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "ci_width": round(ci_width, 4),
        "ci_covers_truth": bool(ci_covers_truth),
    }

    print(f"\nATE Evaluation:")
    print(f"  Estimated: ${estimated_ate:.2f}  |  True: ${true_ate:.2f}")
    print(f"  Abs error: ${abs_error:.2f}  |  Rel error: {rel_error_pct:.1f}%")
    print(f"  95% CI covers truth: {ci_covers_truth}")
    return result


# ── CATE Recovery ─────────────────────────────────────────────────────────────

def evaluate_cate(
    cate_estimated: np.ndarray,
    cate_true: np.ndarray,
) -> dict:
    """
    Compare estimated CATEs to true CATEs (available for synthetic data).
    """
    r2 = r2_score(cate_true, cate_estimated)
    rmse = np.sqrt(np.mean((cate_estimated - cate_true) ** 2))
    pearson_r, pearson_p = stats.pearsonr(cate_true, cate_estimated)
    bias = np.mean(cate_estimated - cate_true)

    result = {
        "r2": round(float(r2), 4),
        "rmse": round(float(rmse), 4),
        "pearson_r": round(float(pearson_r), 4),
        "pearson_p": round(float(pearson_p), 6),
        "mean_bias": round(float(bias), 4),
    }

    print(f"\nCATE Recovery:")
    print(f"  R²:        {r2:.4f}")
    print(f"  RMSE:      ${rmse:.2f}")
    print(f"  Pearson ρ: {pearson_r:.4f}  (p={pearson_p:.2e})")
    print(f"  Mean bias: ${bias:.2f}")
    return result


# ── Propensity Overlap ────────────────────────────────────────────────────────

def check_positivity(propensity: np.ndarray, T: np.ndarray) -> dict:
    """
    Propensity score overlap / positivity diagnostic.
    Flags extreme propensity scores that may indicate lack of overlap.
    """
    p_treated = propensity[T == 1]
    p_control = propensity[T == 0]

    extremes = np.mean((propensity < 0.05) | (propensity > 0.95))
    overlap_region = np.mean(
        (propensity >= propensity[T == 0].quantile(0.01) if hasattr(propensity, 'quantile')
         else np.quantile(propensity[T == 0], 0.01))
    )

    result = {
        "prop_treated_mean": round(float(p_treated.mean()), 4),
        "prop_control_mean": round(float(p_control.mean()), 4),
        "prop_extreme_scores": round(float(extremes), 4),
        "positivity_concern": extremes > 0.10,
    }

    print(f"\nPropensity Score Diagnostics:")
    print(f"  Treated:  mean propensity = {p_treated.mean():.3f}  |  std = {p_treated.std():.3f}")
    print(f"  Control:  mean propensity = {p_control.mean():.3f}  |  std = {p_control.std():.3f}")
    print(f"  Extreme scores (<5% or >95%): {extremes:.1%}")
    if extremes > 0.10:
        print("  ⚠  Positivity concern: >10% of scores are extreme.")
    else:
        print("  ✓  Positivity assumption appears satisfied.")
    return result


# ── Covariate Balance (SMD) ───────────────────────────────────────────────────

def covariate_balance(
    X: np.ndarray,
    T: np.ndarray,
    feature_names: list,
    top_k: int = 10,
) -> pd.DataFrame:
    """
    Compute Standardized Mean Differences (SMD) for each feature.
    SMD < 0.1 is conventionally 'balanced'.
    """
    treated_mask = T == 1
    control_mask = T == 0

    smds = []
    for i, name in enumerate(feature_names):
        x_t = X[treated_mask, i]
        x_c = X[control_mask, i]
        pooled_std = np.sqrt((x_t.std() ** 2 + x_c.std() ** 2) / 2)
        smd = (x_t.mean() - x_c.mean()) / (pooled_std + 1e-8)
        smds.append({"feature": name, "smd": round(float(smd), 4), "abs_smd": round(abs(float(smd)), 4)})

    df = pd.DataFrame(smds).sort_values("abs_smd", ascending=False)
    imbalanced = df[df["abs_smd"] > 0.1]
    print(f"\nCovariate Balance: {len(imbalanced)}/{len(feature_names)} features with |SMD| > 0.1")
    print(f"  Max |SMD|: {df['abs_smd'].max():.4f} ({df.iloc[0]['feature']})")
    return df.head(top_k)


# ── Final Report ──────────────────────────────────────────────────────────────

def generate_final_report(
    dml_results: dict,
    segment_summary: dict,
    refutation_report: dict,
    bias_analysis: dict,
    out_path: str = "results/final_report.json",
) -> dict:
    """Aggregate all results into a single final report."""

    dml_ate = dml_results["econml_linear_dml"]["ate"]
    naive_ols_ate = bias_analysis["naive_ols"]["ate"]
    bias_pct = bias_analysis["naive_ols_bias"]["bias_pct"]

    report = {
        "summary": {
            "dml_ate": dml_ate,
            "dml_ci": [dml_results["econml_linear_dml"]["ci_lower"],
                       dml_results["econml_linear_dml"]["ci_upper"]],
            "naive_ols_ate": naive_ols_ate,
            "ols_bias_pct": bias_pct,
            "cate_top20": segment_summary["top20_cate"],
            "cate_bottom20": segment_summary["bot20_cate"],
            "cate_ratio": segment_summary["cate_ratio"],
            "projected_monthly_savings": segment_summary["projected_monthly_savings"],
            "refutation_all_passed": refutation_report["all_passed"],
            "refutation_min_p": refutation_report["min_p_value"],
        },
        "full_dml_results": dml_results,
        "bias_analysis": bias_analysis,
        "segment_summary": segment_summary,
        "refutation_report": refutation_report,
    }

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n{'='*60}")
        print(f"FINAL REPORT SAVED → {out_path}")
        print(f"{'='*60}")
        print(f"  DML ATE:       +${dml_ate:.2f}  (95% CI: ${report['summary']['dml_ci'][0]:.2f}–${report['summary']['dml_ci'][1]:.2f})")
        print(f"  Naive OLS ATE: +${naive_ols_ate:.2f}  (bias: +{bias_pct:.0f}%)")
        print(f"  CATE ratio:    {segment_summary['cate_ratio']:.1f}×  (top/bottom 20%)")
        print(f"  Monthly savings: ~${segment_summary['projected_monthly_savings']:,.0f}")
        print(f"  Refutation tests: {'ALL PASSED ✓' if refutation_report['all_passed'] else 'SOME FAILED ✗'}")

    return report


if __name__ == "__main__":
    print("Run pipeline.py for the full evaluation flow.")
