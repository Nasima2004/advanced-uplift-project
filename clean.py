"""Preprocessing CLI and functions. Use iterative imputer and target-aware operations."""
import argparse
import pandas as pd
import numpy as np
from sklearn.impute import IterativeImputer
from sklearn.ensemble import IsolationForest
from ..utils.config import cfg

def basic_clean(df):
    # drop duplicates
    df = df.drop_duplicates().reset_index(drop=True)
    return df

def iterative_impute(df, numeric_cols):
    imp = IterativeImputer(random_state=cfg.random_seed)
    df[numeric_cols] = imp.fit_transform(df[numeric_cols])
    return df

def remove_outliers_by_group(df, numeric_cols, group_col='treatment'):
    out_idx = []
    for g, sub in df.groupby(group_col):
        iso = IsolationForest(random_state=cfg.random_seed)
        idx = iso.fit_predict(sub[numeric_cols])
        mask = idx == 1
        out_idx.extend(sub[~mask].index.tolist())
    df = df.drop(index=set(out_idx))
    return df

def preprocess_pipeline(input_path, output_path):
    df = pd.read_csv(input_path)
    df = basic_clean(df)
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    df = iterative_impute(df, numeric_cols)
    df = remove_outliers_by_group(df, numeric_cols)
    df.to_parquet(output_path, index=False)
    print('Saved processed data to', output_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=cfg.raw_path)
    parser.add_argument('--output', default=cfg.processed_path)
    args = parser.parse_args()
    preprocess_pipeline(args.input, args.output)
