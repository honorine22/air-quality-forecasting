
import pandas as pd
import numpy as np

def load_datasets(train_path='data/train.csv', test_path='data/test.csv'):
    """Load train and test datasets from CSV files."""
    try:
        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)
        return train, test
    except FileNotFoundError as e:
        print(f"Error: Could not find datasets at {train_path} or {test_path}")
        raise e

def clean_missing_values(df, col='pm2.5'):
    """Fill missing values using forward and backward fill."""
    if col in df.columns:
        df[col] = df[col].ffill().bfill()
    return df
