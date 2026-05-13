# Student Performance Prediction App

A deployable ML system that predicts student final exam scores based on study hours, previous scores, and sleep hours. Includes monitoring with Prometheus and Grafana.

## Project Structure

```
student_performance_project/
├── data/
│   └── student_scores.csv          # Dataset (5000 rows)
├── model/
│   └── model.pkl                   # Trained model artifact
├── app/
│   ├── train.py                    # Training pipeline
│   ├── app.py                      # Gradio application
│   ├── requirements.txt            # Python dependencies
│   ├── Dockerfile                  # Container definition
│   └── logs.txt                    # Auto-generated prediction logs
├── prometheus.yml                  # Prometheus scrape config
├── docker-compose.yml              # Full stack orchestration
└── README.md                       # This file
```

## How to Run

### 1. Train the Model

```bash
cd student_performance_project
python app/train.py
```

This loads `data/student_scores.csv`, trains a LinearRegression model, and saves it to `model/model.pkl`.

### 2. Run the Gradio App (Local)

```bash
python app/app.py
```

Open [http://localhost:7860](http://localhost:7860) in your browser.

### 3. Docker Build & Run

```bash
cd student_performance_project
docker build -t student-performance-app -f app/Dockerfile .
docker run -p 7860:7860 -p 8000:8000 student-performance-app
```

### 4. Full Stack with Monitoring (Docker Compose)

```bash
cd student_performance_project
docker-compose up --build
```

- **Gradio App:** [http://localhost:7860](http://localhost:7860)
- **Prometheus:** [http://localhost:9090](http://localhost:9090)
- **Grafana:** [http://localhost:3000](http://localhost:3000) (admin/admin)

## Monitoring

### How It Works

1. The Gradio app exposes Prometheus metrics on port 8000:
   - `prediction_requests_total` - Counter of total predictions
   - `prediction_latency_seconds` - Histogram of prediction latency
   - `last_prediction_value` - Gauge of last predicted score
   - `average_prediction_value` - Running average of predictions

2. Prometheus scrapes these metrics every 5 seconds.

3. Grafana connects to Prometheus and visualises:
   - Request counts over time
   - Average predictions over time
   - Model latency distribution
   - System-level Prometheus metrics

### Grafana Dashboard Setup

1. Open Grafana at `http://localhost:3000`
2. Add Prometheus data source: `http://prometheus:9090`
3. Create a new dashboard with panels for:
   - `prediction_requests_total` (counter graph)
   - `rate(prediction_requests_total[5m])` (request rate)
   - `average_prediction_value` (gauge)
   - `histogram_quantile(0.95, prediction_latency_seconds_bucket)` (P95 latency)

## Assumptions & Limitations

- Model uses simple LinearRegression for interpretability
- Dataset is synthetic with 5000 samples
- Prometheus metrics are available only when `prometheus-client` is installed
- Docker setup requires Docker and Docker Compose installed on the host
