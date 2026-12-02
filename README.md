# Real-Time Sentiment Analysis System with Web Scraping

A production-grade Python solution for real-time text data ingestion, streaming NLP processing, sentiment classification, PostgreSQL storage, Redis atomic counter metrics, FastAPI endpoints, and interactive Streamlit analytics.

---

## 1. Project Objective

The system continuously collects text data (tweets, news articles, Reddit discussions, public web reviews, and synthetic demo streams) based on user-configured keywords or topics, processes the text through an NLP and TF-IDF pipeline, predicts sentiment using machine learning models (Multinomial Naive Bayes, Logistic Regression, Linear SVM), stores historical predictions in PostgreSQL, tracks atomic real-time counters in Redis, and visualizes live trends and negative sentiment alerts via a Streamlit dashboard.

---

## 2. Problem Statement & Proposed System

### Existing Systems
Traditional sentiment analysis tools rely on batch processing, manual survey aggregation, or monolithic REST API endpoints that fail under continuous real-time social streams. They lack real-time threshold alert mechanisms, fault tolerance during API outages, and low-latency feature extraction.

### Proposed System Architecture
The proposed system addresses these gaps by introducing an asynchronous, microservice-style streaming pipeline powered by Apache Kafka, Redis atomic counters, PostgreSQL historical logging, scikit-learn ML inference, FastAPI REST services, and Streamlit visualization.

```mermaid
flowchart TD
    A[Data Collectors: Tweepy / NewsAPI / Reddit / Web Scraper / Demo Generator] --> B[Kafka Topic: raw_posts]
    B --> C[NLP Preprocessing: clean_text]
    C --> D[TF-IDF Vectorization: max_features=5000]
    D --> E[ML Sentiment Model: Naive Bayes / LogReg / Linear SVM]
    E --> F[Kafka Topic: scored_posts]
    F --> G[Storage Consumer & Alert Service]
    G --> H[(PostgreSQL Database)]
    G --> I[(Redis Atomic Counters)]
    G --> J[Alert Engine: Console / Slack / DB]
    H --> K[FastAPI REST Backend]
    I --> K
    K --> L[Streamlit Dashboard & Brand Comparison]
```

---

## 3. Technology Stack

- **Programming**: Python 3.10+
- **Data Collection**: Tweepy (X/Twitter), NewsAPI, PRAW (Reddit), BeautifulSoup4 (Public Scraper), Demo Data Generator
- **Streaming Pipeline**: Apache Kafka (`kafka-python`) with in-memory fallback
- **NLP & Preprocessing**: NLTK (Tokenization, Stopwords, Lemmatization)
- **Feature Extraction**: scikit-learn `TfidfVectorizer` (`max_features=5000`, `ngram_range=(1,2)`)
- **Machine Learning**: Multinomial Naive Bayes, Logistic Regression, Linear SVM (with `CalibratedClassifierCV`)
- **Storage**: PostgreSQL (SQLAlchemy ORM) & Redis (Atomic Counters & Rolling Stats)
- **Backend API**: FastAPI & Uvicorn
- **Dashboard**: Streamlit & Plotly
- **Model Persistence**: `joblib`
- **Testing**: Pytest
- **Containerization**: Docker & Docker Compose

---

## 4. Installation & Setup

### Prerequisites
- Python 3.10 or higher
- Git

### Local Setup Instructions

1. **Clone & Navigate into Project**:
   ```bash
   cd d:/ML PROJECT/sentiment-analysis-system
   ```

2. **Create & Activate Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Configuration**:
   Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```

---

## 5. Model Training & Evaluation

To train the machine learning classifiers, evaluate metrics, rank models by **Negative-Class F1-Score**, and persist the best pipeline artifact (`sentiment_pipeline.pkl`):

```bash
python ml/train.py
```

### Evaluation Output Sample
| Model | Accuracy | Negative Precision | Negative Recall | Negative F1 | Macro F1 | Latency (ms/sample) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 0.9333 | 0.9000 | 1.0000 | **0.9474** | 0.9327 | 0.052 ms |
| **Multinomial Naive Bayes** | 0.8667 | 0.8182 | 1.0000 | **0.9000** | 0.8611 | 0.038 ms |
| **Linear SVM** | 0.8667 | 0.8182 | 1.0000 | **0.9000** | 0.8611 | 0.041 ms |

---

## 6. Running the Real-Time Pipeline

### Option 1: Standalone Demo Mode (No External Services Required)
Run the pipeline orchestrator script. It starts the NLP preprocessing, model prediction, database storage, and synthetic streaming generator:

```bash
python scripts/run_demo.py
```

### Option 2: Docker Compose Setup (Kafka + PostgreSQL + Redis + API + Dashboard)
To launch the full microservices infrastructure using Docker:

```bash
docker compose up --build
```

---

## 7. Starting the API & Dashboard

### 1. Launch FastAPI REST Service
```bash
uvicorn app.api.main:app --reload --port 8000
```
- Interactive Swagger Documentation: [http://localhost:8000/docs](http://localhost:8000/docs)
- ReDoc Documentation: [http://localhost:8000/redoc](http://localhost:8000/redoc)

### 2. Launch Streamlit Live Dashboard
```bash
streamlit run dashboard/streamlit_app.py
```
- Access live UI at: [http://localhost:8501](http://localhost:8501)

---

## 8. API Endpoint Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health status and model load state |
| `GET` | `/api/v1/sentiment/stats` | Real-time atomic counters and rolling sentiment % |
| `GET` | `/api/v1/sentiment/trends` | Historical hourly sentiment trends from PostgreSQL |
| `GET` | `/api/v1/posts` | Paginated post listing with keyword/sentiment filters |
| `POST` | `/api/v1/predict` | Real-time single text classification endpoint |
| `POST` | `/api/v1/collect` | On-demand web scraping (Google News RSS) or demo ingestion |
| `GET` | `/api/v1/keywords` | Top frequent terms extracted from negative posts |
| `GET` | `/api/v1/alerts` | Historical sentiment threshold alerts |
| `GET` | `/api/v1/model` | Active ML model metadata and evaluation metrics |

---

## 9. Deploying to Vercel

This repository is pre-configured for zero-config deployment on **Vercel**:

- **Serverless Backend**: [`api/index.py`](api/index.py) exposes the FastAPI application (`app.api.main:app`) using lightweight dependencies in [`api/requirements.txt`](api/requirements.txt) and pure-Python portable ML inference (`ml/artifacts/sentiment_model.json`) to stay well under Vercel's 250 MB serverless bundle limit.
- **Web Dashboard**: [`public/`](public/index.html) serves an interactive live dashboard at `/` with real-time sentiment prediction, live Google News RSS web scraping (`POST /api/v1/collect`), trend charts, mentions filtering, brand comparison, and model benchmarks.
- **Routing**: [`vercel.json`](vercel.json) rewrites `/api/*`, `/health`, `/docs`, `/redoc`, and `/openapi.json` to the FastAPI serverless function.

### Deploy Steps
1. Import the GitHub repository into [Vercel](https://vercel.com/new) (or run `vercel --prod` from the project root).
2. *(Optional)* Configure `DATABASE_URL` (e.g., Neon/Supabase PostgreSQL) and `REDIS_URL` (e.g., Upstash Redis) in Vercel Project Environment Variables for persistent cross-instance storage; otherwise the app automatically uses `/tmp/sentiment_demo.db` SQLite fallback with `DEMO_MODE=true`.

---

## 10. Testing & Quality Assurance

Run the unit and integration test suite using `pytest`:

```bash
pytest tests/ -v
```

Tests cover:
- Standardized NLP Text Cleaner (`test_preprocessing.py`)
- Real-Time Inference & Score Calibration (`test_model.py`)
- Alert Threshold Evaluation & Cooldown (`test_alerts.py`)
- FastAPI REST Endpoints (`test_api.py`)

---

## 11. Limitations & Future Enhancements

### Sarcasm Handling
Classical TF-IDF n-gram models struggle with subtle contextual sarcasm (e.g., *"Great, another application crash. Amazing."*). The modular design allows seamless replacement with transformer models (BERT/RoBERTa/DeBERTa) or fine-tuned LSTMs.

### Multilingual Support
The current NLP preprocessor uses English stopword sets and lemmatization. Multilingual expansion can be integrated by adding multilingual transformers (e.g., XLM-RoBERTa).
