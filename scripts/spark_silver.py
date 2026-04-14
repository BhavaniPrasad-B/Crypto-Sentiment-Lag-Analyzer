"""
CRYPTO SENTIMENT LAG ANALYZER - STAGE 3: SILVER LAYER
Script: spark_silver.py
Purpose: Data cleaning, timestamp normalization (UTC), and deduplication.
Process: Bronze Parquet -> Cleaned Silver Parquet.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_unixtime, to_timestamp, round as spark_round
)
from pyspark.sql.types import DoubleType
import glob

spark = SparkSession.builder \
    .appName("Silver_Data_Cleaner") \
    .config("spark.sql.shuffle.partitions", "4") \
    .config("spark.driver.memory", "2g") \
    .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
    .getOrCreate()

BASE = "./data"


def build_silver_trades():
    print("Action: Processing Silver Trades...")
    files = glob.glob(f"{BASE}/2_bronze/trades/*.parquet")

    df = spark.read.parquet(*files)

    # Filtering and Timestamp Correction (Binance microsecond logic)
    silver = df \
        .filter(col("price").isNotNull() & (col("price") > 0)) \
        .withColumn(
        "trade_time",
        to_timestamp(from_unixtime(col("timestamp_ms") / 1_000_000))
    ) \
        .filter(col("trade_time") >= "2026-01-13") \
        .withColumn("price", spark_round(col("price"), 2)) \
        .select("trade_time", "price") \
        .dropDuplicates(["trade_time"]) \
        .orderBy("trade_time")

    silver.write.mode("overwrite").parquet(f"{BASE}/3_silver/trades/")
    print(f"Result: Silver Trades Cleaned ({silver.count():,} rows)")


def build_silver_tweets():
    print("Action: Processing Silver Tweets...")
    files = glob.glob(f"{BASE}/2_bronze/tweets/*.parquet")
    df = spark.read.parquet(*files)

    silver = df \
        .filter(col("sentiment_score").isNotNull() & col("timestamp_ms").isNotNull()) \
        .withColumn(
        "tweet_time",
        to_timestamp(col("timestamp_ms"), "yyyy-MM-dd HH:mm:ss")
    ) \
        .filter(col("tweet_time").between("2026-01-13", "2026-03-01")) \
        .withColumn("sentiment_score", col("sentiment_score").cast(DoubleType())) \
        .select("tweet_time", "sentiment_score") \
        .dropDuplicates(["tweet_time"]) \
        .orderBy("tweet_time")

    silver.write.mode("overwrite").parquet(f"{BASE}/3_silver/tweets/")
    print(f"Result: Silver Tweets Cleaned ({silver.count():,} rows)")


if __name__ == "__main__":
    build_silver_trades()
    build_silver_tweets()
    spark.stop()