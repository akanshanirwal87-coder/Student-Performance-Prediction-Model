# Prometheus & Grafana Observability Stack

This folder contains the local open-source observability stack for monitoring the FastAPI inference service (`src/api/main.py`):

- **`prometheus/prometheus.yml`**: Scrapes `student-performance-api:8000/metrics` every 15 seconds.
- **`grafana/provisioning/`**: Automatically provisions the Prometheus datasource and registers the dashboards folder on startup.
- **`grafana/dashboards/student_performance_dashboard.json`**: Pre-built Grafana dashboard displaying:
  - Total Predictions Served (`spp_predictions_total`)
  - Unusual Input Alerts (`spp_unusual_inputs_total`)
  - Model Pipeline Load Status (`spp_model_loaded`)
  - API p95 Latency (`spp_http_request_duration_seconds_bucket`)
  - HTTP Request Rate & Status Breakdown (`spp_http_requests_total`)
  - Predicted Performance Tier & Final Grade (`G3`) Distributions

## Launch with Docker Compose
```powershell
docker compose up --build
```
- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Docs:** `http://localhost:8000/docs`
- **FastAPI Metrics:** `http://localhost:8000/metrics`
- **Prometheus UI:** `http://localhost:9090`
- **Grafana Dashboard:** `http://localhost:3000` (folder: *MLOps Monitoring*)
