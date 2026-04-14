"""
CRYPTO SENTIMENT LAG ANALYZER - STAGE 1: INGESTION
Script: twitter_producer.py
Purpose: Reads raw Twitter data, calculates VADER sentiment scores, and sends to Kafka.
Medallion Layer: Source -> Bronze (via Kafka)
"""

import pandas as pd
from kafka import KafkaProducer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import json
import os

# Configuration
KAFKA_BROKER = 'localhost:9092'
TOPIC_NAME = 'raw_tweets'
TWEET_FILE = './data/1_raw/tweets.csv'

# Kafka Producer Setup [cite: 738, 1134]
producer = KafkaProducer(
    bootstrap_servers=[KAFKA_BROKER],
    value_serializer=lambda x: json.dumps(x).encode('utf-8'),
    compression_type='gzip'
)

# NLP: VADER scorer calculates sentiment (-1.0 to +1.0) [cite: 584, 587]
analyzer = SentimentIntensityAnalyzer()

def ingest_historical_tweets():
    if not os.path.exists(TWEET_FILE):
        print(f"Error: {TWEET_FILE} not found.")
        return

    print(f"--- Starting Ingestion: {TOPIC_NAME} (22.4M Source) ---")

    # Chunking handles large scale social media data [cite: 738, 1121]
    for chunk in pd.read_csv(
            TWEET_FILE,
            usecols=['date', 'text'],
            chunksize=50000,
            engine='python',
            on_bad_lines='skip'
    ):
        chunk = chunk.dropna(subset=['text'])

        for _, row in chunk.iterrows():
            # Real-time sentiment analysis [cite: 738, 1133]
            sentiment = analyzer.polarity_scores(str(row['text']))['compound']

            tweet_data = {
                "timestamp_ms": str(row['date']),
                "text": str(row['text']),
                "sentiment_score": float(sentiment)
            }
            producer.send(TOPIC_NAME, value=tweet_data)

        producer.flush()
        print(f"Success: Sent batch of {len(chunk)} tweets with VADER scores.")

if __name__ == "__main__":
    ingest_historical_tweets()