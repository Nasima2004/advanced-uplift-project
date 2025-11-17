"""S-learner, T-learner, X-learner, DR-learner wrappers using scikit-learn API style."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from lightgbm import LGBMClassifier

class SLearner(BaseEstimator):
    def __init__(self, base_model=None):
        self.base_model = base_model or LGBMClassifier(random_state=42)

    def fit(self, X, y, treatment):
        X_ = X.copy()
        X_['treatment'] = treatment
        self.model = self.base_model.fit(X_, y)
        return self

    def predict_uplift(self, X):
        X_t = X.copy(); X_t['treatment'] = 1
        X_c = X.copy(); X_c['treatment'] = 0
        p1 = self.model.predict_proba(X_t)[:,1]
        p0 = self.model.predict_proba(X_c)[:,1]
        return p1 - p0

class TLearner(BaseEstimator):
    def __init__(self, base_model=None):
        self.base_model = base_model or LGBMClassifier(random_state=42)

    def fit(self, X, y, treatment):
        self.model_t = self.base_model.fit(X[treatment==1], y[treatment==1])
        self.model_c = self.base_model.fit(X[treatment==0], y[treatment==0])
        return self

    def predict_uplift(self, X):
        p1 = self.model_t.predict_proba(X)[:,1]
        p0 = self.model_c.predict_proba(X)[:,1]
        return p1 - p0

class XLearner(BaseEstimator):
    def __init__(self, base_model=None):
        self.t_learner = TLearner(base_model=base_model)

    def fit(self, X, y, treatment):
        self.t_learner.fit(X, y, treatment)
        mu0 = self.t_learner.model_c.predict_proba(X)[:,1]
        mu1 = self.t_learner.model_t.predict_proba(X)[:,1]
        d = np.where(treatment==1, y - mu0, mu1 - y)
        self.effect_model_t = LGBMClassifier(random_state=42)
        self.effect_model_c = LGBMClassifier(random_state=42)
        self.effect_model_t.fit(X[treatment==1], d[treatment==1])
        self.effect_model_c.fit(X[treatment==0], d[treatment==0])
        return self

    def predict_uplift(self, X):
        tau_t = self.effect_model_t.predict_proba(X)[:,1]
        tau_c = self.effect_model_c.predict_proba(X)[:,1]
        return 0.5 * (tau_t + tau_c)
