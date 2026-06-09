"""
src/dml_estimator.py
--------------------
Double / Debiased ML (DML) for unbiased ATE estimation.

Implements the partially linear Robinson (1988) model via cross-fitting
(Chernozhukov et al., 2018). Uses LightGBM as the nuisance learner
for both E[Y|X] and E[T|X] via 5-fold cross-fitting.

Key output:
  - ATE estimate (θ)
  - 95% confidence interval via HC3 standard errors
  - Comparison to naive OLS
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from econml.dml import LinearDML
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_predict, KFold

warnings.filterwarnings("ignore")


# ── Nuisance learners ─────────────────────────────────────────────────────────

def _make_outcome_model():
    return LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )


def _make_treatment_model():
    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )


# ── Manual DML (for transparency / comparison) ────────────────────────────────

def dml_manual(
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    n_folds: int = 5,
    random_state: int = 42,
) -> dict:
    """
    Manual Robinson (1988) Double ML via cross-fitting.

    Returns
    -------
    dict with keys: ate, se, ci_lower, ci_upper, t_stat, p_value,
                    y_residuals, t_residuals
    """
    print("Running manual DML with 5-fold cross-fitting...")
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    Y_hat = cross_val_predict(_make_outcome_model(), X, Y, cv=kf, method="predict")
    T_hat = cross_val_predict(_make_treatment_model(), X, T, cv=kf, method="predict_proba")[:, 1]

    Y_res = Y - Y_hat
    T_res = T - T_hat

    # OLS on residuals: θ = cov(T̃, Ỹ) / var(T̃)
    theta = np.dot(T_res, Y_res) / np.dot(T_res, T_res)

    # HC3 standard error (heteroskedasticity-robust)
    n = len(Y)
    eps = Y_res - theta * T_res
    h = T_res ** 2 / np.dot(T_res, T_res)           # hat values (diagonal of H)
    hc3_weights = eps ** 2 / (1 - h) ** 2
    var_theta = np.sum(T_res ** 2 * hc3_weights) / np.dot(T_res, T_res) ** 2
    se = np.sqrt(var_theta)

    from scipy import stats
    t_stat = theta / se
    p_value = 2 * stats.t.sf(abs(t_stat), df=n - 1)

    result = {
        "method": "Manual DML (Robinson 1988)",
        "ate": round(float(theta), 4),
        "se": round(float(se), 4),
        "ci_lower": round(float(theta - 1.96 * se), 4),
        "ci_upper": round(float(theta + 1.96 * se), 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_value), 6),
        "n_folds": n_folds,
        "n_samples": n,
    }

    print(f"  ATE: +${result['ate']:.2f}  (95% CI: ${result['ci_lower']:.2f} – ${result['ci_upper']:.2f})")
    return result, Y_res, T_res


# ── EconML LinearDML (production-grade) ───────────────────────────────────────

def dml_econml(
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    n_folds: int = 5,
) -> dict:
    """
    LinearDML from EconML with LightGBM nuisance models.
    Uses cross-fitting and provides inference via bootstrap.
    """
    print("Running EconML LinearDML...")

    est = LinearDML(
        model_y=_make_outcome_model(),
        model_t=_make_treatment_model(),
        discrete_treatment=True,
        cv=n_folds,
        random_state=42,
    )
    est.fit(Y, T, X=None, W=X)  # W = confounders, X=None → constant effect

    ate = est.ate(X=None)
    ate_lb, ate_ub = est.ate_interval(X=None, alpha=0.05)

    result = {
        "method": "EconML LinearDML",
        "ate": round(float(ate), 4),
        "ci_lower": round(float(ate_lb), 4),
        "ci_upper": round(float(ate_ub), 4),
        "n_folds": n_folds,
        "n_samples": len(Y),
    }

    print(f"  ATE: +${result['ate']:.2f}  (95% CI: ${result['ci_lower']:.2f} – ${result['ci_upper']:.2f})")
    return result, est


def run_dml(
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    out_path: str = "results/ate_results.json",
) -> dict:
    """Run both DML implementations, return combined results."""
    manual_result, Y_res, T_res = dml_manual(X, T, Y)
    econml_result, est = dml_econml(X, T, Y)

    combined = {
        "manual_dml": manual_result,
        "econml_linear_dml": econml_result,
    }

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(combined, f, indent=2)
        print(f"Saved ATE results → {out_path}")

    return combined, Y_res, T_res, est


if __name__ == "__main__":
    from src.preprocessing import run_preprocessing
    X, T, Y, _ = run_preprocessing()
    run_dml(X, T, Y)
