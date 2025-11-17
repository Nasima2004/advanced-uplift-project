import shap
import numpy as np

def shap_for_uplift(model, X, nsamples=100):
    uplift = model.predict_uplift(X)
    from sklearn.tree import DecisionTreeRegressor
    sur = DecisionTreeRegressor(max_depth=4)
    sur.fit(X, uplift)
    explainer = shap.TreeExplainer(sur)
    shap_vals = explainer.shap_values(X)
    return shap_vals, explainer
