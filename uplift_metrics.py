import numpy as np
import pandas as pd

def qini_curve(y_true, treatment, scores, pos_label=1):
    df = pd.DataFrame(dict(y=y_true, t=treatment, s=scores))
    df = df.sort_values('s', ascending=False).reset_index(drop=True)
    df['cum_treated'] = df['t'].cumsum()
    df['cum_control'] = (~df['t'].astype(bool)).cumsum()
    df['cum_y_treated'] = (df['y'] * df['t']).cumsum()
    df['cum_y_control'] = (df['y'] * (1 - df['t'])).cumsum()
    df['inc'] = df['cum_y_treated'] - (df['cum_treated'] * (df['cum_y_control'] / (df['cum_control'].replace(0, np.nan))))
    df['inc'] = df['inc'].fillna(method='ffill').fillna(0)
    return df['inc'].values

def qini_score(y_true, treatment, scores):
    inc = qini_curve(y_true, treatment, scores)
    random = np.linspace(0, inc[-1], len(inc))
    return np.trapz(inc - random)

def auuc_score(y_true, treatment, scores):
    inc = qini_curve(y_true, treatment, scores)
    return np.trapz(inc)

def bootstrap_ci(metric_fn, y, t, scores, n_boot=500, alpha=0.05, seed=42):
    rng = np.random.RandomState(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        vals.append(metric_fn(y[idx], t[idx], scores[idx]))
    lo = np.percentile(vals, 100*alpha/2)
    hi = np.percentile(vals, 100*(1-alpha/2))
    return np.mean(vals), (lo, hi)
