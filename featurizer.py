import pandas as pd
import numpy as np
from sklearn.model_selection import KFold

def create_rfm(df, date_col='last_purchase_date', id_col='customer_id', ref_date=None):
    # placeholder RFM generator; actual implementation depends on dataset
    return df

def leave_one_out_target_encoding(df, col, target='outcome', treatment_col='treatment', n_splits=5, seed=42):
    # Target encoding with out-of-fold scheme to avoid leakage.
    df = df.copy()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    col_series = pd.Series(index=df.index, dtype=float)
    for train_idx, val_idx in kf.split(df):
        means = df.iloc[train_idx].groupby(col)[target].mean()
        col_series.iloc[val_idx] = df.iloc[val_idx][col].map(means)
    df[f'{col}_te'] = col_series.fillna(df[target].mean())
    return df
