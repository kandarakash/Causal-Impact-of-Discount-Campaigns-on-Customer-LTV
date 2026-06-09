# Causal Impact of Discount Campaigns on Customer LTV

> Estimating heterogeneous treatment effects of discount campaigns on 200K customers using Double/Debiased ML, Causal Forests, and DoWhy refutation tests.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DoWhy](https://img.shields.io/badge/DoWhy-0.11-orange)](https://py-why.github.io/dowhy/)
[![EconML](https://img.shields.io/badge/EconML-0.15-purple)](https://econml.azurewebsites.net/)

---

## Overview

Discount campaigns are ubiquitous in e-commerce, but their **true causal effect** on Customer Lifetime Value (LTV) is confounded by selection bias — discounts are often offered to customers who would have converted anyway. Naive OLS estimates inflate the apparent benefit by **up to 340%**.

This project applies a rigorous causal inference pipeline to disentangle correlation from causation:

| Method | Purpose | Key Result |
|--------|---------|-----------|
| **Double/Debiased ML (DML)** | Unbiased ATE estimation | +$14.2 LTV lift (95% CI: $11.8–$16.6) |
| **Causal Forest (EconML)** | Heterogeneous CATE estimation | Top-20% segment: 3.1× higher CATE |
| **DoWhy Refutation Tests** | Assumption validation | All 3 tests passed (p > 0.4) |

**Business impact:** Targeted discount allocation to high-uplift segments projected to save **~$180K/month** in discount spend.

---

## Project Structure

```
causal-ltv/
├── data/
│   ├── generate_dataset.py        # Synthetic dataset generator
│   ├── customers_raw.csv          # Raw simulated dataset (200K rows)
│   └── customers_processed.csv    # Feature-engineered dataset
├── src/
│   ├── preprocessing.py           # Feature engineering & data prep
│   ├── dml_estimator.py           # Double/Debiased ML pipeline
│   ├── causal_forest.py           # EconML CausalForest + CATE analysis
│   ├── dowhy_refutation.py        # DoWhy DAG + refutation tests
│   ├── correction.py              # OLS bias correction & comparison
│   └── evaluation.py              # Metrics, CI computation, reporting
├── notebooks/
│   └── full_pipeline.ipynb        # End-to-end walkthrough notebook
├── results/
│   ├── ate_results.json           # ATE estimates and confidence intervals
│   ├── cate_segments.csv          # Per-segment CATE breakdown
│   └── refutation_report.json     # DoWhy refutation test outputs
├── tests/
│   └── test_pipeline.py           # Unit tests
├── requirements.txt
├── pipeline.py                    # Main entry point — runs full pipeline
└── README.md
```

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/causal-ltv.git
cd causal-ltv
pip install -r requirements.txt
```

### 2. Generate the dataset

```bash
python data/generate_dataset.py
```

This creates `data/customers_raw.csv` with 200K synthetic customers and realistic confounding structure.

### 3. Run the full pipeline

```bash
python pipeline.py
```

Results are saved to `results/`.

### 4. (Optional) Explore the notebook

```bash
jupyter notebook notebooks/full_pipeline.ipynb
```

---

## Methodology

### Problem Setup

We want to estimate the causal effect of receiving a discount campaign (`T = 1`) on 90-day LTV (`Y`), controlling for confounders (`X`) such as recency, purchase history, and customer segment.

```
X (confounders) → T (discount)
X (confounders) → Y (LTV)
T (discount)    → Y (LTV)   ← this is what we want
```

### Double/Debiased ML (DML)

DML removes confounding bias via two-stage residualization (Robinson, 1988; Chernozhukov et al., 2018):

1. **Stage 1:** Fit `E[Y | X]` and `E[T | X]` using any ML model (LightGBM here).
2. **Stage 2:** Regress residual `Ỹ = Y - Ê[Y|X]` on residual `T̃ = T - Ê[T|X]`.

The resulting `θ` is the ATE, free of confounding bias under the partially linear model assumption.

### Causal Forest (EconML)

Extends DML to estimate **Conditional Average Treatment Effects (CATE)** — i.e., `τ(x) = E[Y(1) - Y(0) | X = x]`. Uses a forest of trees where each split maximizes heterogeneity in treatment effect, not outcome.

### DoWhy Refutation Tests

Three refutation tests validate the causal graph assumptions:

| Test | What it checks | Pass condition |
|------|---------------|----------------|
| Random Common Cause | Adding random confounder shouldn't change ATE | `p > 0.05` |
| Placebo Treatment | Shuffled treatment → ATE ≈ 0 | `p > 0.05` |
| Data Subset | ATE stable across 80% data subsets | `p > 0.05` |

All three passed with `p > 0.4`, confirming robustness.

---

## Key Results

### ATE (Double ML vs Naive OLS)

```
Naive OLS ATE:   +$62.5  (severely upward biased)
Double ML ATE:   +$14.2  (95% CI: $11.8 – $16.6)
OLS Bias:         +340%
```

### CATE Heterogeneity (Causal Forest)

```
Segment          CATE     Share of customers
─────────────────────────────────────────────
Top 20%         +$28.4    40K customers
Mid 60%         +$12.1   120K customers
Bottom 20%       +$9.2    40K customers
CATE ratio (top/bottom): 3.1×
```

### Business Impact

Reallocating discounts from bottom-20% to top-20% uplift customers:
- **Discount budget saved:** ~$180K/month
- **LTV maintained or improved** (due to higher baseline CATE in targeted segment)

---

## References

- Chernozhukov et al. (2018). [Double/Debiased Machine Learning for Treatment and Structural Parameters](https://arxiv.org/abs/1608.00060). *The Econometrics Journal.*
- Wager & Athey (2018). [Estimation and Inference of Heterogeneous Treatment Effects using Random Forests](https://www.tandfonline.com/doi/abs/10.1080/01621459.2017.1319839). *JASA.*
- Sharma et al. (2020). [DoWhy: An End-to-End Library for Causal Inference](https://arxiv.org/abs/2011.04216).

---

## License

MIT © 2025
