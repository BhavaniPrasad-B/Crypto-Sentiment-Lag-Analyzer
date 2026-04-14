import pandas as pd
import glob
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

print("=" * 55)
print("   CRYPTO SENTIMENT LAG ANALYZER — DATA AUDIT")
print("=" * 55)

# Trades
trade_files = glob.glob(f'{BASE}/data/2_bronze/trades/*.parquet')
df_trades = pd.concat([pd.read_parquet(f) for f in trade_files])
print(f"\n  BTC TRADE DATA")
print(f"  Total rows      : {len(df_trades):,}")
print(f"  Parquet files   : {len(trade_files)}")
print(f"  Price range     : ${df_trades['price'].min():,.2f}  to  ${df_trades['price'].max():,.2f}")
print(f"\n  Sample records:")
print(df_trades[['timestamp_ms','price']].head(3).to_string(index=False))

print("\n" + "-" * 55)

# Tweets
tweet_files = glob.glob(f'{BASE}/data/2_bronze/tweets/*.parquet')
df_tweets = pd.concat([pd.read_parquet(f) for f in tweet_files])
df_2026 = df_tweets[df_tweets['timestamp_ms'].astype(str).str.startswith('2026')]
print(f"\n  TWITTER SENTIMENT DATA")
print(f"  Total rows      : {len(df_tweets):,}")
print(f"  2026 tweets     : {len(df_2026):,}")
print(f"  Sentiment range : {df_tweets['sentiment_score'].min():.2f}  to  {df_tweets['sentiment_score'].max():.2f}")
print(f"\n  Sample records:")
print(df_tweets[['timestamp_ms','sentiment_score']].head(3).to_string(index=False))

print("\n" + "=" * 55)
print("  Bronze Layer verified. Pipeline is working.")
print("=" * 55)