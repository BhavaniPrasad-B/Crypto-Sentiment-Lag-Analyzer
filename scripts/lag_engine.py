"""
CRYPTO SENTIMENT LAG ANALYZER - STAGE 5: ANALYSIS
Script: lag_engine.py
Purpose: Calculates Pearson Correlation across 30-minute offsets to find the 'Reaction Window'.
Metric: Micro-Sentiment (Twitter) vs. Price Change.
"""

import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import json
import glob
import os

# Base directory for relative pathing
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_gold_data():
    """Loads aggregated Gold Layer data for high-precision correlation."""
    trade_files = glob.glob(f"{BASE}/data/4_gold/trades/*.parquet")
    tweet_files = glob.glob(f"{BASE}/data/4_gold/tweets/*.parquet")

    trades = pd.concat([pd.read_parquet(f) for f in trade_files])
    tweets = pd.concat([pd.read_parquet(f) for f in tweet_files])

    # Normalizing timestamps to local UTC for alignment
    trades['window_start'] = pd.to_datetime(trades['window_start']).dt.tz_localize(None)
    tweets['window_start'] = pd.to_datetime(tweets['window_start']).dt.tz_localize(None)

    # Calculating Micro-Price movements (Delta)
    trades['price_change'] = trades['close'].diff().fillna(0)
    return trades[trades['price_change'] != 0].copy(), tweets

def run_lag_engine(trades, tweets):
    """Sweeps 0 to 30 minute lags to detect the point of maximum sentiment impact."""
    results = []
    for lag_minutes in range(0, 31):
        tweets_shifted = tweets.copy()
        tweets_shifted['window_start'] = tweets_shifted['window_start'] + pd.Timedelta(minutes=lag_minutes)

        merged = pd.merge(trades[['window_start', 'price_change']],
                          tweets_shifted[['window_start', 'avg_sentiment']],
                          on='window_start', how='inner')

        if len(merged) < 30: continue

        r, p_value = pearsonr(merged['avg_sentiment'], merged['price_change'])
        results.append({
            'offset_minutes': lag_minutes,
            'pearson_r': round(float(r), 4),
            'p_value': round(float(p_value), 6),
            'sample_size': len(merged)
        })
    return results

if __name__ == "__main__":
    trades, tweets = load_gold_data()
    results = run_lag_engine(trades, tweets)
    # Finding the 'Reaction Window' - the peak correlation point
    best = max(results, key=lambda x: abs(x['pearson_r']))
    print(f"Reaction Window Found: {best['offset_minutes']} mins (r={best['pearson_r']})")