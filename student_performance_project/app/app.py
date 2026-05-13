"""
app.py - Gradio Application for Student Performance Prediction

Two-tab UI:
  1. Predict Score - Input features, get predicted FinalScore
  2. Monitoring Dashboard - View stats, recent logs, and alerts
"""

import os
import json
import joblib
import gradio as gr
import pandas as pd
from datetime import datetime

try:
    from prometheus_client import Counter, Histogram, Gauge, start_http_server
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs.txt")

# Load model
model = None
try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    print(f"WARNING: Could not load model: {e}")

# Prometheus metrics (if available)
if PROMETHEUS_AVAILABLE:
    PREDICTION_COUNT = Counter(
        "prediction_requests_total",
        "Total number of prediction requests"
    )
    PREDICTION_LATENCY = Histogram(
        "prediction_latency_seconds",
        "Prediction request latency"
    )
    PREDICTION_VALUE = Gauge(
        "last_prediction_value",
        "Last predicted final score"
    )
    AVG_PREDICTION = Gauge(
        "average_prediction_value",
        "Running average of predicted scores"
    )
    # Start Prometheus metrics server on port 8000
    try:
        start_http_server(8000)
        print("Prometheus metrics server started on port 8000")
    except Exception as e:
        print(f"Could not start Prometheus server: {e}")

# Tracking
prediction_history = []


def log_prediction(study_hours, previous_score, sleep_hours, predicted_score):
    """Log prediction to logs.txt."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = (
        f"[{timestamp}] Inputs: StudyHours={study_hours}, "
        f"PreviousScore={previous_score}, SleepHours={sleep_hours} "
        f"-> Predicted FinalScore={predicted_score:.2f}\n"
    )
    with open(LOG_PATH, "a") as f:
        f.write(log_entry)
    return log_entry.strip()


def predict_score(study_hours, previous_score, sleep_hours):
    """Predict final exam score."""
    if model is None:
        return "ERROR: Model not loaded. Run train.py first."

    import time
    start = time.time()

    features = [[study_hours, previous_score, sleep_hours]]
    predicted = model.predict(features)[0]
    predicted = round(max(0, min(100, predicted)), 2)

    latency = time.time() - start

    # Log
    log_prediction(study_hours, previous_score, sleep_hours, predicted)

    # Track
    prediction_history.append({
        "timestamp": datetime.now().isoformat(),
        "study_hours": study_hours,
        "previous_score": previous_score,
        "sleep_hours": sleep_hours,
        "predicted_score": predicted,
        "latency": latency
    })

    # Prometheus metrics
    if PROMETHEUS_AVAILABLE:
        PREDICTION_COUNT.inc()
        PREDICTION_LATENCY.observe(latency)
        PREDICTION_VALUE.set(predicted)
        if prediction_history:
            avg = sum(p["predicted_score"] for p in prediction_history) / len(prediction_history)
            AVG_PREDICTION.set(avg)

    return f"Predicted Final Score: {predicted}"


def get_dashboard():
    """Generate monitoring dashboard content."""
    total = len(prediction_history)

    if total == 0:
        return (
            "No predictions yet.",
            "N/A",
            "No logs available.",
            "No alerts."
        )

    # Average predicted score
    avg_score = sum(p["predicted_score"] for p in prediction_history) / total
    avg_text = f"{avg_score:.2f}"

    # Last 10 log entries
    try:
        with open(LOG_PATH, "r") as f:
            lines = f.readlines()
        last_10 = "".join(lines[-10:]) if lines else "No logs yet."
    except FileNotFoundError:
        last_10 = "Log file not found."

    # Alerts
    alerts = []
    for p in prediction_history[-5:]:
        if p["predicted_score"] > 95:
            alerts.append(
                f"HIGH SCORE ALERT: Predicted {p['predicted_score']:.2f} "
                f"at {p['timestamp']}"
            )
        if p["study_hours"] < 2:
            alerts.append(
                f"LOW INPUT ALERT: StudyHours={p['study_hours']} "
                f"at {p['timestamp']}"
            )
        if p["previous_score"] < 35:
            alerts.append(
                f"LOW INPUT ALERT: PreviousScore={p['previous_score']} "
                f"at {p['timestamp']}"
            )

    if model is None:
        alerts.insert(0, "CRITICAL: Model not loaded!")

    alert_text = "\n".join(alerts) if alerts else "No alerts. System operating normally."

    return (
        f"Total Predictions: {total}",
        f"Average Predicted Score: {avg_text}",
        last_10,
        alert_text
    )


# ============================================================
# Gradio Interface
# ============================================================

with gr.Blocks(title="Student Performance Predictor", theme=gr.themes.Soft()) as app:
    gr.Markdown("# Student Performance Prediction App")
    gr.Markdown("Predict a student's final exam score based on study hours, "
                "previous score, and sleep hours.")

    with gr.Tab("Predict Score"):
        gr.Markdown("### Enter Student Details")
        with gr.Row():
            study_input = gr.Slider(
                minimum=1, maximum=9, step=1, value=5,
                label="Study Hours (per day)"
            )
            prev_input = gr.Slider(
                minimum=30, maximum=95, step=1, value=60,
                label="Previous Score"
            )
            sleep_input = gr.Slider(
                minimum=5, maximum=8, step=1, value=7,
                label="Sleep Hours (per day)"
            )
        predict_btn = gr.Button("Predict Final Score", variant="primary")
        output = gr.Textbox(label="Prediction Result", lines=2)
        predict_btn.click(
            fn=predict_score,
            inputs=[study_input, prev_input, sleep_input],
            outputs=output
        )

    with gr.Tab("Monitoring Dashboard"):
        gr.Markdown("### System Monitoring")
        refresh_btn = gr.Button("Refresh Dashboard", variant="secondary")
        total_preds = gr.Textbox(label="Total Predictions", lines=1)
        avg_pred = gr.Textbox(label="Average Predicted Score", lines=1)
        recent_logs = gr.Textbox(label="Last 10 Log Entries", lines=12)
        alerts_box = gr.Textbox(label="Alerts", lines=4)
        refresh_btn.click(
            fn=get_dashboard,
            inputs=[],
            outputs=[total_preds, avg_pred, recent_logs, alerts_box]
        )


if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
