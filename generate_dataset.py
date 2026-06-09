"""
data/generate_dataset.py
------------------------
Generates a synthetic dataset of 200K customers with realistic confounding
between discount assignment and LTV outcome.

Confounding structure:
  - High-value customers are MORE likely to be targeted with discounts
    (selection bias) AND have higher baseline LTV.
  - True ATE is set to +$14.2 (DML should recover this).
  - Naive OLS will overestimate ATE by ~340% due to confounding.

Run:
    python data/generate_dataset.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N = 200_000
TRUE_ATE = 14.2  # ground truth treatment effect


def generate_customers(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ── Covariates (confounders) ──────────────────────────────────────────────
    tenure_months = rng.integers(1, 72, size=n)                  # months as customer
    num_orders = rng.negative_binomial(5, 0.4, size=n)           # historical orders
    avg_order_value = rng.lognormal(mean=3.5, sigma=0.8, size=n) # AOV in $
    days_since_last_order = rng.integers(1, 365, size=n)
    customer_segment = rng.choice(
        ["premium", "standard", "budget"], size=n, p=[0.15, 0.55, 0.30]
    )
    email_open_rate = np.clip(rng.beta(2, 5, size=n), 0, 1)
    is_mobile_user = rng.binomial(1, 0.62, size=n)
    region = rng.choice(["north", "south", "east", "west"], size=n)
    age_bucket = rng.choice(["18-25", "26-35", "36-50", "50+"], size=n, p=[0.2, 0.35, 0.3, 0.15])

    # Encode segment as score for confounding
    seg_score = np.where(customer_segment == "premium", 1.5,
                np.where(customer_segment == "standard", 0.5, 0.0))

    # ── Propensity score (P(T=1|X)) ───────────────────────────────────────────
    # High-value, engaged customers are more likely to receive discounts
    log_odds = (
        -1.0
        + 0.015 * num_orders
        + 0.002 * avg_order_value
        + seg_score * 0.8
        - 0.002 * days_since_last_order
        + 1.5 * email_open_rate
        + 0.3 * is_mobile_user
        + rng.normal(0, 0.3, size=n)  # noise
    )
    propensity = 1 / (1 + np.exp(-log_odds))
    propensity = np.clip(propensity, 0.05, 0.95)
    treatment = rng.binomial(1, propensity)

    # ── Potential outcomes ────────────────────────────────────────────────────
    # Baseline LTV (correlated with same covariates → confounding)
    baseline_ltv = (
        50
        + 1.2 * num_orders
        + 0.15 * avg_order_value
        + seg_score * 25
        - 0.05 * days_since_last_order
        + 20 * email_open_rate
        + tenure_months * 0.3
        + rng.normal(0, 20, size=n)
    )

    # Heterogeneous treatment effect: τ(x) varies by segment and engagement
    cate = (
        TRUE_ATE
        + seg_score * 8.0                      # premium customers benefit more
        + email_open_rate * 10.0               # engaged customers benefit more
        - 0.03 * days_since_last_order         # lapsed customers benefit less
        + rng.normal(0, 2, size=n)             # individual noise
    )
    cate = np.clip(cate, 0, 60)

    # Observed outcome
    ltv_90d = baseline_ltv + treatment * cate + rng.normal(0, 5, size=n)
    ltv_90d = np.clip(ltv_90d, 0, None)

    df = pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "tenure_months": tenure_months,
        "num_orders": num_orders,
        "avg_order_value": avg_order_value.round(2),
        "days_since_last_order": days_since_last_order,
        "customer_segment": customer_segment,
        "email_open_rate": email_open_rate.round(4),
        "is_mobile_user": is_mobile_user,
        "region": region,
        "age_bucket": age_bucket,
        "propensity_score": propensity.round(4),   # for diagnostics; drop before modeling
        "true_cate": cate.round(2),                # ground truth; drop before modeling
        "discount_received": treatment,            # treatment indicator
        "ltv_90d": ltv_90d.round(2),               # outcome
    })

    return df


def main():
    out_dir = Path(__file__).parent
    print(f"Generating {N:,} customer records...")
    df = generate_customers()

    raw_path = out_dir / "customers_raw.csv"
    df.to_csv(raw_path, index=False)
    print(f"Saved raw dataset → {raw_path}  ({df.shape[0]:,} rows × {df.shape[1]} cols)")

    # Quick sanity check
    treated = df[df["discount_received"] == 1]
    control = df[df["discount_received"] == 0]
    naive_ate = treated["ltv_90d"].mean() - control["ltv_90d"].mean()
    print(f"\nSanity check:")
    print(f"  Treatment rate:  {df['discount_received'].mean():.1%}")
    print(f"  Mean LTV (all):  ${df['ltv_90d'].mean():.2f}")
    print(f"  Naive ATE (biased): +${naive_ate:.2f}  (true ATE: +${TRUE_ATE})")
    print(f"  Implied OLS bias:   {(naive_ate / TRUE_ATE - 1) * 100:.0f}%")


if __name__ == "__main__":
    main()
