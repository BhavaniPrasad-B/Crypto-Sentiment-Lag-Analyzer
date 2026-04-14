"""
CRYPTO SENTIMENT LAG ANALYZER - STAGE 4: GOLD LAYER
Script: gold_aggregator.py
Purpose: Aggregates Silver data into 1-minute OHLC candles and Sentiment windows.
Result: Final tables used for Lag Correlation and ML Prediction.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, window, avg, first, last, max as s_max, min as s_min, count
import glob

spark = SparkSession.builder \
    .appName("Gold_Analytics_Layer") \
    .config("spark.sql.shuffle.partitions", "4") \
    .getOrCreate()

BASE = "./data"

def build_gold_trades():
    print("Action: Generating Gold OHLC Candles (1-min)...")
    df = spark.read.parquet(f"{BASE}/3_silver/trades/*.parquet")

    # Time-window aggregation for Financial Analysis
    gold = df \
        .groupBy(window(col("trade_time"), "1 minute")) \
        .agg(
            first("price").alias("open"),
            s_max("price").alias("high"),
            s_min("price").alias("low"),
            last("price").alias("close"),
            count("price").alias("trade_count")
        ) \
        .withColumn("window_start", col("window.start")) \
        .drop("window") \
        .orderBy("window_start")

    gold.write.mode("overwrite").parquet(f"{BASE}/4_gold/trades/")
    print(f"Result: Gold Trades Aggregated ({gold.count():,} candles)")

def build_gold_tweets():
    print("Action: Generating Gold Sentiment Averages (1-min)...")
    df = spark.read.parquet(f"{BASE}/3_silver/tweets/*.parquet")

    gold = df \
        .groupBy(window(col("tweet_time"), "1 minute")) \
        .agg(
            avg("sentiment_score").alias("avg_sentiment"),
            count("sentiment_score").alias("tweet_count")
        ) \
        .withColumn("window_start", col("window.start")) \
        .drop("window") \
        .orderBy("window_start")

    gold.write.mode("overwrite").parquet(f"{BASE}/4_gold/tweets/")
    print(f"Result: Gold Sentiment Aggregated ({gold.count():,} windows)")

if __name__ == "__main__":
    build_gold_trades()
    build_gold_tweets()
    spark.stop()