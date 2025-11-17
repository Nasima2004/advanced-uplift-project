# Advanced Uplift Modeling Project

**Advanced Causal Inference: Heterogeneous Treatment Effects using Uplift Modeling**

This repository contains a research-grade implementation of uplift modeling and causal inference techniques to estimate heterogeneous treatment effects and produce business-actionable targeting strategies.

## Key features
- Data preprocessing pipeline with careful leakage avoidance
- Multiple meta-learners: S/T/X/DR, Causal Forests, Bayesian Causal Forest
- Hyperparameter tuning (Optuna) with nested CV optimizing Qini/AUUC
- Evaluation with Qini curves, AUUC, bootstrap CIs, paired tests
- SHAP-based explanations for uplift predictions
- Robustness checks: sensitivity to unobserved confounding, PS trimming, covariate shift
- Reproducible environment (Docker), CI pipeline and unit tests

## Quickstart
1. Create environment: `pip install -r requirements.txt` or use Docker
2. Place raw CSV in `data/raw/raw_data.csv`
3. Run preprocessing: `make preprocess`
4. Train models: `make train`
5. Evaluate: `make evaluate`

Detailed instructions are in `docs/reproducibility.md`.
