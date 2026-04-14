"""
CRYPTO SENTIMENT LAG ANALYZER - STAGE 1: INGESTION
Script: binance_producer.py
Purpose: Reads raw Binance BTC/USDT tick data and produces JSON messages to Kafka.
Medallion Layer: Source -> Bronze (via Kafka)
"""

import pandas as pd
from kafka import KafkaProducer
import json
import os

# Configuration
KAFKA_BROKER = 'localhost:9092'
TOPIC_NAME = 'raw_trades'
DATA_FILES = [
    './data/1_raw/trades_01.csv',
    './data/1_raw/trades_02.csv'
]

# Schema Definition: Binance raw CSV has no header
COLUMN_NAMES = [
    'trade_id', 'price', 'qty', 'quote_qty',
    'timestamp_ms', 'is_buyer_maker', 'is_best_match'
]

# Kafka Producer Setup
producer = KafkaProducer(
    bootstrap_servers=[KAFKA_BROKER],
    value_serializer=lambda x: json.dumps(x).encode('utf-8'),
    batch_size=65536,
    compression_type='gzip'
)

def ingest_historical_trades():
    print(f"--- Starting Ingestion: {TOPIC_NAME} ---")

    for file_path in DATA_FILES:
        if not os.path.exists(file_path):
            print(f"Skipping: {file_path} not found.")
            continue

        print(f"Processing File: {file_path}")
        # Processing in 100k row chunks to manage MacBook M2 RAM
        for chunk in pd.read_csv(
            file_path,
            names=COLUMN_NAMES,
            header=None,
            chunksize=100000
        ):
            # Select relevant features for the Bronze Layer
            records = chunk[['timestamp_ms', 'price', 'qty']].copy()
            records['timestamp_ms'] = records['timestamp_ms'].astype(int)
            records['price'] = records['price'].astype(float)
            records['qty'] = records['qty'].astype(float)

            for record in records.to_dict(orient='records'):
                producer.send(TOPIC_NAME, value=record)

            producer.flush()
            print(f"Success: Batch of {len(records)} rows sent to Kafka.")

if __name__ == "__main__":
    ingest_historical_trades()