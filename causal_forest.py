try:
    from econml.dml import CausalForestDML
except Exception:
    CausalForestDML = None

class CausalForestWrapper:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.model = None

    def fit(self, X, y, treatment):
        if CausalForestDML is None:
            raise ImportError('econml not installed')
        self.model = CausalForestDML(**self.kwargs)
        self.model.fit(y, treatment, X=X)
        return self

    def predict_uplift(self, X):
        return self.model.effect(X)
