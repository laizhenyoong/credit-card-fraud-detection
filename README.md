# 💳 Credit Card Fraud Detection

A fraud-detection API that catches shady transactions as they happen, basically a mini Stripe Radar.

How it works: train an anomaly-detection model on the [Kaggle credit card fraud dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud), serve it through a FastAPI endpoint, and stream transactions through Kafka so it scores them in real time.