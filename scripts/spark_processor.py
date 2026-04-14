"""
CRYPTO SENTIMENT LAG ANALYZER - STAGE 2: BRONZE LAYER
Script: spark_processor.py
Purpose: Consumes raw Kafka topics and writes immutable Parquet files.
Technology: Spark Structured Streaming, Kafka, Snappy Compression.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col
from pyspark.sql.types import StructType, StructField, StringType, LongType, DoubleType

# Initialize Spark with optimized shuffle partitions for local M2/i7 hardware
spark = SparkSession.builder \
    .appName("Bronze_Ingestion_Engine") \
    .config("spark.sql.shuffle.partitions", "4") \
    .config("spark.driver.memory", "2g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Source Schemas for strict typing during ingestion
trade_schema = StructType([
    StructField("timestamp_ms", LongType(), True),
    StructField("price", DoubleType(), True),
    StructField("volume", DoubleType(), True)
])

tweet_schema = StructType([
    StructField("timestamp_ms", StringType(), True),
    StructField("text", StringType(), True),
    StructField("sentiment_score", DoubleType(), True)
])

BASE_PATH = "./data"

def start_bronze_stream(topic, schema, output_folder):
    """
    Creates a Structured Stream from Kafka to the Bronze Parquet Layer.
    """
    return spark.readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", "localhost:9092") \
        .option("subscribe", topic) \
        .option("startingOffsets", "earliest") \
        .load() \
        .selectExpr("CAST(value AS STRING)") \
        .select(from_json(col("value"), schema).alias("data")) \
        .select("data.*") \
        .writeStream \
        .format("parquet") \
        .option("path", f"{BASE_PATH}/2_bronze/{output_folder}") \
        .option("checkpointLocation", f"{BASE_PATH}/checkpoints/{output_folder}") \
        .trigger(processingTime='10 seconds') \
        .start()

if __name__ == "__main__":
    print("--- Spark Engine Active: Ingesting into Bronze Layer ---")

    trades_stream = start_bronze_stream("raw_trades", trade_schema, "trades")
    tweets_stream = start_bronze_stream("raw_tweets", tweet_schema, "tweets")

    trades_stream.awaitTermination()
    tweets_stream.awaitTermination()