# Local Kubernetes Deployment Guide

Deploy the **Student Performance Prediction System** (both the **Streamlit Dashboard** and **FastAPI REST API**) on a local Kubernetes cluster (**Docker Desktop Kubernetes**, **Minikube**, or **Kind**) using the single `student-performance:latest` container image.

---

## 1. Prerequisites
- Local Kubernetes cluster running (`Docker Desktop` with Kubernetes enabled, `Minikube`, or `Kind`)
- `kubectl` CLI installed
- `docker` CLI installed

---

## 2. Build the Container Image

```powershell
docker build -t student-performance:latest .
```

- **Docker Desktop Kubernetes:** Image is immediately available locally (`imagePullPolicy: IfNotPresent`).
- **Minikube:** Load the image into Minikube:
  ```powershell
  minikube image load student-performance:latest
  ```
- **Kind:** Load the image into Kind:
  ```powershell
  kind load docker-image student-performance:latest
  ```

---

## 3. Apply Kubernetes Manifests

```powershell
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/api-deployment.yaml
kubectl apply -f k8s/api-service.yaml

# Optional: Create ConfigMap from dashboard JSON & deploy Prometheus + Grafana
kubectl create configmap grafana-dashboard-json `
  --from-file=monitoring/grafana/dashboards/student_performance_dashboard.json `
  -n student-performance --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f k8s/monitoring.yaml
```

---

## 4. Verify Pods & Services

```powershell
kubectl get all -n student-performance
kubectl get pvc -n student-performance
```

Wait until pods show `1/1 Running`:
- **Streamlit Dashboard (NodePort `30501`):** `http://localhost:30501`
- **FastAPI Swagger UI (NodePort `30800`):** `http://localhost:30800/docs`
- **Prometheus UI (NodePort `30900`):** `http://localhost:30900`
- **Grafana Dashboard (NodePort `30300`):** `http://localhost:30300`

Or use `kubectl port-forward`:
```powershell
# Streamlit
kubectl port-forward -n student-performance svc/student-performance-web 8501:8501

# FastAPI
kubectl port-forward -n student-performance svc/student-performance-api 8000:8000
```

---

## 5. Clean Up / Delete Resources

```powershell
kubectl delete namespace student-performance
```
