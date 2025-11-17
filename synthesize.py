"""Synthetic RCT generator for validation and ablation tests"""
import numpy as np
import pandas as pd

def generate_synthetic(n=10000, p_treat=0.5, seed=42):
    np.random.seed(seed)
    X1 = np.random.normal(0,1,size=n)
    X2 = np.random.binomial(1,0.3,size=n)
    # true heterogeneous treatment effect
    tau = 0.5 * (X1 > 0).astype(float) + 1.0 * X2
    treatment = np.random.binomial(1, p_treat, size=n)
    base = 0.1 * X1 + 0.3 * X2
    # potential outcomes
    y0 = (base + np.random.normal(0,1,size=n)) > 0.5
    y1 = (base + tau + np.random.normal(0,1,size=n)) > 0.5
    outcome = np.where(treatment==1, y1, y0).astype(int)
    df = pd.DataFrame(dict(X1=X1, X2=X2, treatment=treatment, outcome=outcome, tau=tau))
    return df
