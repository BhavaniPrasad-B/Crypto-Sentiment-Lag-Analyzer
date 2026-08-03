# 🚀 Crypto Sentiment Lag Analyzer
### Macro vs. Micro Sentiment for Bitcoin Price Analysis: A Distributed Lag-Adaptive Pipeline

[![Tech Stack](https://img.shields.io/badge/Stack-Kafka%20|%20Spark%20|%20Python-blue)](https://github.com/)
[![License](https://img.shields.io/badge/Status-Provisional%20Patent%20Filed-orange)](https://github.com/)
[![Plagiarism](https://img.shields.io/badge/DrillBit-5%25%20Original-green)](https://github.com/)

## 📌 Project Overview
[cite_start]This project is a high-performance data engineering pipeline designed to analyze the impact of social media (Twitter) and market-wide sentiment (Fear and Greed Index) on Bitcoin price volatility[cite: 60, 193]. [cite_start]We processed **309.7 million raw trade records** and **22.4 million tweets** to discover the **"Reaction Window"**—the exact time lag where sentiment most accurately predicts price movement[cite: 64, 65, 123, 194].

### **Key Findings**
* [cite_start]**Macro Dominance:** Market-wide sentiment (Fear & Greed) shows a **48x stronger impact** on price ($r = 0.8634$) than individual tweets ($r = -0.0185$)[cite: 70, 85, 205].
* [cite_start]**Optimal Lag:** The most reliable "Reaction Window" for macro sentiment is **24 hours**, while micro-sentiment (Twitter) showed negligible correlation across all offsets[cite: 69, 85, 201].
* [cite_start]**Prediction Accuracy:** Our Linear Regression model achieved **66.7% directional accuracy** with an $R^2$ of **0.8782**, explaining nearly 88% of price variance[cite: 70, 176, 214].

---

## 🏗️ System Architecture (Medallion Design)
[cite_start]The system is built on a distributed **Kafka-Spark** architecture using the **Medallion Design Pattern** to ensure data integrity at scale[cite: 72, 139].

1. [cite_start]**Ingestion (Source):** Python producers stream raw Binance tick data and VADER-scored tweets into Kafka topics[cite: 140, 141].
2. [cite_start]**Bronze Layer:** Immutable raw storage of Kafka streams via Spark Structured Streaming[cite: 144].
3. [cite_start]**Silver Layer:** Data cleaning, microsecond-to-UTC timestamp normalization, and deduplication[cite: 145].
4. [cite_start]**Gold Layer:** Final aggregation into 1-minute OHLC (Open, High, Low, Close) candles and sentiment averages[cite: 145].

---

## 🛠️ Tech Stack
* [cite_start]**Data Streaming:** Apache Kafka (Confluent/Docker) [cite: 143]
* [cite_start]**Processing Engine:** Apache Spark (Structured Streaming) [cite: 144]
* [cite_start]**NLP:** VADER Sentiment Analysis [cite: 132]
* [cite_start]**Machine Learning:** Scikit-Learn (Linear Regression) [cite: 166]
* [cite_start]**Dashboard:** Streamlit & Plotly [cite: 155, 156]
* [cite_start]**Database:** Parquet (Snappy Compressed) [cite: 144]

---

## 📂 Repository Structure
```text
├── scripts/
│   ├── binance_producer.py    # Ingests 309M+ trade records
│   ├── twitter_producer.py    # NLP processing for 22M+ tweets
│   ├── spark_processor.py     # Bronze layer stream processing
│   ├── spark_silver.py        # Data cleaning & normalization
│   ├── gold_aggregator.py     # OHLC & Sentiment aggregation
│   ├── lag_engine.py          # Pearson Correlation Lag Analysis
│   ├── ml_predictor.py        # Price forecasting model
├── dashboard/
│   ├── app.py                 # Streamlit UI
├── data/                      # (Git-ignored) Medallion layers
└── docker-compose.yml         # Kafka/Zookeeper environment

```

---
📜 Research & Compliance
Plagiarism Score: 5% (Verified via DrillBit).
+1

Format: IEEE Standard Research Paper included in documentation.
+1

Novelty: Filed for provisional patent regarding the Distributed Lag-Adaptive Pipeline architecture.

---

🚀 How to Run-
Start Infrastructure: docker-compose up -d

Install Dependencies: pip install -r requirements.txt

Run Pipeline: Execute producers followed by the Spark processor.

Launch Dashboard: streamlit run dashboard/app.py
