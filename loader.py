import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from ..utils.config import cfg

def load_raw(path=None):
    path = path or cfg.raw_path
    return pd.read_csv(path)

def stratified_train_val_test(df, treatment_col='treatment', outcome_col='outcome', test_size=0.2, val_size=0.1, seed=None):
    seed = seed or cfg.random_seed
    # Create a stratify column combining treatment and outcome to preserve joint distribution
    strat_col = df[treatment_col].astype(str) + '_' + df[outcome_col].astype(str)
    train_val, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=strat_col)
    strat_col_tv = train_val[treatment_col].astype(str) + '_' + train_val[outcome_col].astype(str)
    val_rel = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=val_rel, random_state=seed, stratify=strat_col_tv)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
