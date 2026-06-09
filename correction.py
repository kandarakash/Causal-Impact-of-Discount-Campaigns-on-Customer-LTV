"""
src/correction.py
-----------------
Demonstrates the OLS confounding bias and how DML corrects it.

Computes:
  - Naive OLS ATE (biased due to selection into treatment)
  - OLS with manual controls (partial correction)
  - DML ATE (unbiased under the partially linear model)
  - OLS bias = (OLS_ATE / DML_ATE - 1) × 100%

The canonical result: OLS overstates ATE by ~340% because high-value
customers are both more likely to receive discounts AND have higher
baseline LTV, creating spurious positive correlation.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def naive_ols(T: np.ndarray, Y: np.ndarray) -> dict:
    """
    Bivariate OLS: Y ~ β₀ + β₁·T
    No controls — fully confounded.
    """
    T_with_const = sm.add_constant(T)
    model = sm.OLS(Y, T_with_const).fit(cov_type="HC3")
    ate = float(model.params[1])
    ci = model.conf_int(alpha=0.05)
    return {
        "method": "Naive OLS (no controls)",
        "ate": round(ate, 4),
        "ci_lower": round(float(ci.iloc[1, 0]), 4),
        "ci_upper": round(float(ci.iloc[1, 1]), 4),
        "r_squared": round(float(model.rsquared), 4),
        "p_value": round(float(model.pvalues[1]), 6),
    }


def controlled_ols(X: np.ndarray, T: np.ndarray, Y: np.ndarray) -> dict:
    """
    OLS with all observed covariates: Y ~ β₀ + β₁·T + X·γ
    Partially corrects confounding but still assumes linearity.
    """
    XT = np.column_stack([T, X])
    XT_with_const = sm.add_constant(XT)
    model = sm.OLS(Y, XT_with_const).fit(cov_type="HC3")
    ate = float(model.params[1])  # coefficient on T
    ci = model.conf_int(alpha=0.05)
    return {
        "method": "Controlled OLS (linear, all covariates)",
        "ate": round(ate, 4),
        "ci_lower": round(float(ci.iloc[1, 0]), 4),
        "ci_upper": round(float(ci.iloc[1, 1]), 4),
        "r_squared": round(float(model.rsquared), 4),
        "p_value": round(float(model.pvalues[1]), 6),
    }


def compute_bias(ols_ate: float, dml_ate: float) -> dict:
    """
    Quantify OLS bias relative to DML estimate.

    bias_pct = (OLS / DML - 1) × 100
    """
    bias_pct = (ols_ate / dml_ate - 1) * 100 if dml_ate != 0 else float("inf")
    absolute_bias = ols_ate - dml_ate
    return {
        "ols_ate": round(ols_ate, 4),
        "dml_ate": round(dml_ate, 4),
        "absolute_bias": round(absolute_bias, 4),
        "bias_pct": round(bias_pct, 1),
        "bias_direction": "upward" if bias_pct > 0 else "downward",
    }


def run_bias_analysis(
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    dml_ate: float,
    out_path: str = "results/ate_results.json",
) -> dict:
    """
    Full bias correction analysis: OLS vs DML comparison.

    Parameters
    ----------
    dml_ate : float
        ATE from Double ML (used as the reference "true" estimate).
    """
    print("Running OLS bias analysis...")

    naive = naive_ols(T, Y)
    controlled = controlled_ols(X, T, Y)

    naive_bias = compute_bias(naive["ate"], dml_ate)
    controlled_bias = compute_bias(controlled["ate"], dml_ate)

    print(f"\n{'Method':<40} {'ATE':>10} {'95% CI':>25} {'Bias vs DML':>15}")
    print("-" * 92)
    print(f"{'Naive OLS':<40} ${naive['ate']:>9.2f} "
          f"  (${naive['ci_lower']:.2f} – ${naive['ci_upper']:.2f})  "
          f"{naive_bias['bias_pct']:>+.0f}%")
    print(f"{'Controlled OLS':<40} ${controlled['ate']:>9.2f} "
          f"  (${controlled['ci_lower']:.2f} – ${controlled['ci_upper']:.2f})  "
          f"{controlled_bias['bias_pct']:>+.0f}%")
    print(f"{'Double ML (DML)':<40} ${dml_ate:>9.2f}  {'[reference]':>25}")

    result = {
        "naive_ols": naive,
        "controlled_ols": controlled,
        "naive_ols_bias": naive_bias,
        "controlled_ols_bias": controlled_bias,
        "dml_reference_ate": round(dml_ate, 4),
    }

    # Merge into existing ATE results file if it exists
    if out_path and Path(out_path).exists():
        with open(out_path) as f:
            existing = json.load(f)
        existing["bias_analysis"] = result
        with open(out_path, "w") as f:
            json.dump(existing, f, indent=2)
        print(f"\nUpdated {out_path} with bias analysis.")
    elif out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    from src.preprocessing import run_preprocessing
    from src.dml_estimator import run_dml

    X, T, Y, feature_names = run_preprocessing()
    dml_results, _, _, _ = run_dml(X, T, Y)
    dml_ate = dml_results["econml_linear_dml"]["ate"]
    run_bias_analysis(X, T, Y, dml_ate)
