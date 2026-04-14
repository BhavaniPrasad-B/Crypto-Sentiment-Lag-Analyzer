import pandas as pd
import glob
import os
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD = f"{BASE}/data/4_gold"
LIVE = f"{BASE}/data/live"

os.makedirs(f"{LIVE}/trades", exist_ok=True)
os.makedirs(f"{LIVE}/tweets", exist_ok=True)

def safe_write(df, path):
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)  # atomic rename — dashboard never reads incomplete file

def replay():
    print("Loading Gold Layer data...")
    trade_files = glob.glob(f"{GOLD}/trades/*.parquet")
    tweet_files = glob.glob(f"{GOLD}/tweets/*.parquet")

    trades = pd.concat([pd.read_parquet(f) for f in trade_files])
    tweets = pd.concat([pd.read_parquet(f) for f in tweet_files])

    trades['window_start'] = pd.to_datetime(trades['window_start']).dt.tz_localize(None)
    tweets['window_start'] = pd.to_datetime(tweets['window_start']).dt.tz_localize(None)

    trades = trades.sort_values('window_start').reset_index(drop=True)
    tweets = tweets.sort_values('window_start').reset_index(drop=True)

    chunk_size = 200
    total = len(trades)
    print(f"Replaying {total:,} candles...")

    for i in range(chunk_size, total + chunk_size, chunk_size):
        current_chunk = trades.iloc[:min(i, total)].copy()
        current_time = current_chunk['window_start'].max()

        safe_write(current_chunk, f"{LIVE}/trades/live.parquet")

        tweet_chunk = tweets[tweets['window_start'] <= current_time].copy()
        if len(tweet_chunk) > 0:
            safe_write(tweet_chunk, f"{LIVE}/tweets/live.parquet")

        pct = min(i, total) / total * 100
        print(f"[{pct:.1f}%] Replayed to {current_time} — "
              f"{len(current_chunk):,} candles | {len(tweet_chunk):,} tweet windows")

        time.sleep(2)

    print("Replay complete. Restarting...")
    replay()

if __name__ == "__main__":
    replay()