import os
from dataclasses import dataclass

@dataclass
class Config:
    random_seed: int = int(os.environ.get('RANDOM_SEED', 42))
    processed_path: str = 'data/processed/processed_data.parquet'
    raw_path: str = 'data/raw/raw_data.csv'
    artifact_dir: str = 'artifacts'

cfg = Config()
