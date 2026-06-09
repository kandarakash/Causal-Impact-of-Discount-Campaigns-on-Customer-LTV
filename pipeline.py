"""
pipeline.py
-----------
Main entry point for the full causal inference pipeline.

Stages:
  1. Generate synthetic dataset (200K customers)
  2. Preprocess & feature engineer
  3. Naive OLS bias demonstration
  4. Double/Debiased ML (ATE estimation)
  5. Causal Forest (CATE estimation + segment analysis)
  6. DoWhy refutation tests
  7. Evaluation & final report

Usage:
  python pipeline.py                    # Full pipeline
  python pipeline.py --skip-refutation  # Skip slow refutation tests
  python pipeline.py --n 50000          # Run on 50K sample (faster)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main(args):
    t0 = time.time()
    print("=" * 65)
    print(" Causal Impact of Discount Campaigns on Customer LTV")
    print("=" * 65)

    # ── Stage 1: Data generation ──────────────────────────────────────────────
    print("\n[1/6] Generating synthetic dataset...")
    from data.generate_dataset import generate_customers
    df_raw = generate_customers(n=args.n)
    Path("data").mkdir(exist_ok=True)
    df_raw.to_csv("data/customers_raw.csv", index=False)
    print(f"      Generated {len(df_raw):,} rows.")

    # ── Stage 2: Preprocessing ────────────────────────────────────────────────
    print("\n[2/6] Preprocessing & feature engineering...")
    from src.preprocessing import engineer_features, encode_categoricals, prepare_arrays
    df = engineer_features(df_raw)
    true_cate = df_raw["true_cate"].values   # save before encoding drops it
    df = encode_categoricals(df)
    X, T, Y, feature_names = prepare_arrays(df, scale=False)
    print(f"      Feature matrix: {X.shape}")

    # ── Stage 3: OLS bias demonstration ──────────────────────────────────────
    print("\n[3/6] OLS bias analysis...")
    from src.correction import run_bias_analysis

    # Temporarily set dml_ate placeholder; will update after Stage 4
    naive_ate = (Y[T == 1].mean() - Y[T == 0].mean())
    print(f"      Naive ATE (raw difference): +${naive_ate:.2f}")

    # ── Stage 4: Double ML ────────────────────────────────────────────────────
    print("\n[4/6] Double/Debiased ML (ATE estimation)...")
    from src.dml_estimator import run_dml
    dml_results, Y_res, T_res, dml_model = run_dml(X, T, Y)
    dml_ate = dml_results["econml_linear_dml"]["ate"]

    # Now run full bias analysis with DML reference
    bias_analysis = run_bias_analysis(X, T, Y, dml_ate)

    # ── Stage 5: Causal Forest ────────────────────────────────────────────────
    print("\n[5/6] Causal Forest (CATE estimation)...")
    from src.causal_forest import run_causal_forest
    cf_results = run_causal_forest(X, T, Y, feature_names)
    segment_summary = cf_results["segment_summary"]

    # CATE recovery vs ground truth (only valid for synthetic data)
    if args.evaluate_cate:
        from src.evaluation import evaluate_cate
        evaluate_cate(cf_results["cate_df"]["cate"].values, true_cate)

    # ── Stage 6: DoWhy Refutation ─────────────────────────────────────────────
    if not args.skip_refutation:
        print("\n[6/6] DoWhy refutation tests...")
        from src.dowhy_refutation import run_refutation_tests

        # Use a subset for speed if dataset is large
        n_refute = min(args.n, 30_000)
        idx = np.random.default_rng(42).integers(0, len(X), size=n_refute)
        refutation_report = run_refutation_tests(
            X[idx], T[idx], Y[idx],
            feature_names,
            n_simulations=args.n_simulations,
        )
    else:
        print("\n[6/6] Skipping DoWhy refutation tests (--skip-refutation).")
        refutation_report = {"all_passed": None, "min_p_value": None, "tests": {}, "note": "skipped"}

    # ── Final Report ──────────────────────────────────────────────────────────
    print("\n[Final] Generating summary report...")
    from src.evaluation import generate_final_report
    report = generate_final_report(
        dml_results=dml_results,
        segment_summary=segment_summary,
        refutation_report=refutation_report,
        bias_analysis=bias_analysis,
    )

    elapsed = time.time() - t0
    print(f"\nTotal runtime: {elapsed:.1f}s")
    print("Results saved to results/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Causal LTV Pipeline")
    parser.add_argument("--n", type=int, default=200_000, help="Number of customers (default: 200K)")
    parser.add_argument("--skip-refutation", action="store_true", help="Skip DoWhy refutation tests")
    parser.add_argument("--evaluate-cate", action="store_true", help="Evaluate CATE vs ground truth")
    parser.add_argument("--n-simulations", type=int, default=50, help="Refutation Monte Carlo runs")
    args = parser.parse_args()
    main(args)
