"""
tests/test_pipeline.py
----------------------
Unit tests for the causal inference pipeline.

Run with: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

# Make src importable
sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def small_dataset():
    """Generate a small synthetic dataset for fast tests."""
    from data.generate_dataset import generate_customers
    return generate_customers(n=5_000, seed=0)


@pytest.fixture(scope="module")
def preprocessed(small_dataset):
    """Preprocess the small dataset."""
    from src.preprocessing import engineer_features, encode_categoricals, prepare_arrays
    df = engineer_features(small_dataset)
    df = encode_categoricals(df)
    X, T, Y, feature_names = prepare_arrays(df, scale=False)
    return X, T, Y, feature_names


# ── Data Generation Tests ─────────────────────────────────────────────────────

class TestDataGeneration:
    def test_shape(self, small_dataset):
        assert len(small_dataset) == 5_000

    def test_required_columns(self, small_dataset):
        required = [
            "customer_id", "tenure_months", "num_orders", "avg_order_value",
            "days_since_last_order", "customer_segment", "email_open_rate",
            "is_mobile_user", "region", "age_bucket",
            "discount_received", "ltv_90d", "true_cate", "propensity_score",
        ]
        for col in required:
            assert col in small_dataset.columns, f"Missing column: {col}"

    def test_treatment_binary(self, small_dataset):
        assert set(small_dataset["discount_received"].unique()).issubset({0, 1})

    def test_ltv_non_negative(self, small_dataset):
        assert (small_dataset["ltv_90d"] >= 0).all()

    def test_propensity_bounded(self, small_dataset):
        assert small_dataset["propensity_score"].between(0, 1).all()

    def test_treatment_rate(self, small_dataset):
        rate = small_dataset["discount_received"].mean()
        assert 0.1 < rate < 0.9, f"Unreasonable treatment rate: {rate:.2%}"

    def test_naive_bias_exists(self, small_dataset):
        """Naive ATE should be substantially higher than true ATE (340% bias)."""
        treated = small_dataset[small_dataset["discount_received"] == 1]["ltv_90d"].mean()
        control = small_dataset[small_dataset["discount_received"] == 0]["ltv_90d"].mean()
        naive_ate = treated - control
        true_ate = 14.2
        assert naive_ate > true_ate * 1.5, (
            f"Expected substantial upward bias; got naive={naive_ate:.2f}, true={true_ate}"
        )


# ── Preprocessing Tests ───────────────────────────────────────────────────────

class TestPreprocessing:
    def test_no_leakage_cols(self, preprocessed):
        X, T, Y, feature_names = preprocessed
        leakage = {"propensity_score", "true_cate", "customer_id", "discount_received", "ltv_90d"}
        for col in leakage:
            assert col not in feature_names, f"Leakage column present: {col}"

    def test_no_nan(self, preprocessed):
        X, T, Y, feature_names = preprocessed
        assert not np.isnan(X).any(), "NaN in feature matrix"
        assert not np.isnan(T).any(), "NaN in treatment"
        assert not np.isnan(Y).any(), "NaN in outcome"

    def test_treatment_binary(self, preprocessed):
        _, T, _, _ = preprocessed
        assert set(T.astype(int)).issubset({0, 1})

    def test_feature_count(self, preprocessed):
        X, T, Y, feature_names = preprocessed
        assert X.shape[1] == len(feature_names)
        assert len(feature_names) > 10, "Too few features"

    def test_n_samples(self, preprocessed):
        X, T, Y, feature_names = preprocessed
        assert X.shape[0] == T.shape[0] == Y.shape[0] == 5_000


# ── OLS Bias Correction Tests ─────────────────────────────────────────────────

class TestCorrection:
    def test_naive_ols_higher_than_dml(self, preprocessed):
        """Naive OLS should be substantially higher than the true ATE (~14.2)."""
        from src.correction import naive_ols
        X, T, Y, _ = preprocessed
        result = naive_ols(T, Y)
        assert result["ate"] > 14.2, f"Naive OLS should be inflated; got {result['ate']:.2f}"

    def test_controlled_ols_closer(self, preprocessed):
        """Controlled OLS should be closer to true ATE than naive OLS."""
        from src.correction import naive_ols, controlled_ols
        X, T, Y, _ = preprocessed
        naive = naive_ols(T, Y)
        controlled = controlled_ols(X, T, Y)
        true_ate = 14.2
        assert abs(controlled["ate"] - true_ate) < abs(naive["ate"] - true_ate)

    def test_bias_computation(self):
        from src.correction import compute_bias
        result = compute_bias(ols_ate=62.5, dml_ate=14.2)
        assert result["bias_pct"] == pytest.approx(340.1, rel=0.1)
        assert result["bias_direction"] == "upward"


# ── DML Tests ─────────────────────────────────────────────────────────────────

class TestDML:
    def test_ate_reasonable(self, preprocessed):
        """DML ATE should be in [5, 30] for the synthetic dataset."""
        from src.dml_estimator import dml_manual
        X, T, Y, _ = preprocessed
        result, _, _ = dml_manual(X, T, Y, n_folds=3)
        assert 5.0 < result["ate"] < 30.0, f"ATE out of range: {result['ate']:.2f}"

    def test_ci_covers_true_ate(self, preprocessed):
        """95% CI should cover the true ATE of 14.2."""
        from src.dml_estimator import dml_manual
        X, T, Y, _ = preprocessed
        result, _, _ = dml_manual(X, T, Y, n_folds=3)
        true_ate = 14.2
        assert result["ci_lower"] <= true_ate <= result["ci_upper"], (
            f"CI [{result['ci_lower']}, {result['ci_upper']}] does not cover true ATE {true_ate}"
        )

    def test_p_value_significant(self, preprocessed):
        """DML ATE should be statistically significant."""
        from src.dml_estimator import dml_manual
        X, T, Y, _ = preprocessed
        result, _, _ = dml_manual(X, T, Y, n_folds=3)
        assert result["p_value"] < 0.01, f"ATE not significant: p={result['p_value']:.4f}"


# ── Evaluation Tests ──────────────────────────────────────────────────────────

class TestEvaluation:
    def test_ate_evaluation_ci_coverage(self):
        from src.evaluation import evaluate_ate
        result = evaluate_ate(14.5, 11.8, 16.6, true_ate=14.2)
        assert result["ci_covers_truth"] is True

    def test_cate_pearson(self):
        from src.evaluation import evaluate_cate
        rng = np.random.default_rng(0)
        true_cate = rng.normal(14, 5, 1000)
        estimated = true_cate + rng.normal(0, 2, 1000)  # noisy estimates
        result = evaluate_cate(estimated, true_cate)
        assert result["pearson_r"] > 0.8, "CATE estimates should correlate with truth"

    def test_positivity_no_concern_for_clean_data(self, preprocessed):
        from src.evaluation import check_positivity
        from data.generate_dataset import generate_customers
        df = generate_customers(n=5_000, seed=0)
        result = check_positivity(df["propensity_score"].values, df["discount_received"].values)
        # Generated data clips propensity to [0.05, 0.95], so extreme scores should be 0
        assert result["prop_extreme_scores"] == pytest.approx(0.0, abs=0.01)
