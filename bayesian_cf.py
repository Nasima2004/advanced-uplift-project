class BayesianCausalForest:
    def __init__(self):
        pass

    def fit(self, X, y, treatment):
        # Fit a Bayesian model and retain posterior samples for uplift
        raise NotImplementedError

    def predict_posterior(self, X):
        # return posterior mean and credible intervals per individual
        raise NotImplementedError
