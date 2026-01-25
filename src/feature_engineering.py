
import pandas as pd
import numpy as np

def build_comprehensive_features(df_input, is_train=True):
    """
    Perform advanced feature engineering:
    - Log transformation (pm2.5)
    - Cyclical temporal encoding (hour, month)
    - Rolling weather metrics (6h, 12h, 24h)
    - Autoregressive lags (1-12h, 24h)
    """
    df = df_input.copy()
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    # Target Log Transformation (handles skewness)
    if 'pm2.5' in df.columns:
        df['pm2.5'] = np.log1p(df['pm2.5'].ffill().bfill())
    
    # Cyclical Encoding for Time
    hours = df['datetime'].dt.hour
    months = df['datetime'].dt.month
    df['hour_sin'] = np.sin(2 * np.pi * hours / 24)
    df['hour_cos'] = np.cos(2 * np.pi * hours / 24)
    df['month_sin'] = np.sin(2 * np.pi * months / 12)
    df['month_cos'] = np.cos(2 * np.pi * months / 12)
    
    # Rolling Weather Metrics (local context)
    for col in ['TEMP', 'DEWP', 'PRES', 'Iws']:\
        for w in [6, 12, 24]:
            df[f'{col}_roll_mean_{w}'] = df[col].rolling(window=w).mean().ffill().bfill()
            df[f'{col}_roll_std_{w}'] = df[col].rolling(window=w).std().ffill().bfill()
    
    # Lag Features (autoregressive memory)
    lag_list = list(range(1, 13)) + [24]
    for lag in lag_list:
        col_name = f'pm2.5_lag_{lag}'
        if 'pm2.5' in df.columns:
            df[col_name] = df['pm2.5'].shift(lag)
        else:
            df[col_name] = 0.0 # Placeholder for inference
            
    return df.dropna() if is_train else df
