"""Validation tests for Prometheus, Grafana dashboard, Docker Compose, and k8s monitoring."""

from __future__ import annotations

import json

import yaml

from src.config import PROJECT_ROOT


def test_prometheus_and_grafana_configs_valid() -> None:
    prom_cfg = yaml.safe_load(
        (PROJECT_ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text(
            encoding="utf-8"
        )
    )
    assert prom_cfg["scrape_configs"][0]["metrics_path"] == "/metrics"

    ds_cfg = yaml.safe_load(
        (
            PROJECT_ROOT
            / "monitoring"
            / "grafana"
            / "provisioning"
            / "datasources"
            / "prometheus.yml"
        ).read_text(encoding="utf-8")
    )
    assert ds_cfg["datasources"][0]["uid"] == "prometheus-ds"

    prov_cfg = yaml.safe_load(
        (
            PROJECT_ROOT
            / "monitoring"
            / "grafana"
            / "provisioning"
            / "dashboards"
            / "dashboards.yml"
        ).read_text(encoding="utf-8")
    )
    assert prov_cfg["providers"][0]["options"]["path"] == "/var/lib/grafana/dashboards"

    dashboard = json.loads(
        (
            PROJECT_ROOT
            / "monitoring"
            / "grafana"
            / "dashboards"
            / "student_performance_dashboard.json"
        ).read_text(encoding="utf-8")
    )
    assert dashboard["uid"] == "student-performance-mlops"
    assert len(dashboard["panels"]) >= 6


def test_docker_compose_and_k8s_monitoring_valid() -> None:
    compose = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    )
    assert {
        "student-performance",
        "student-performance-api",
        "prometheus",
        "grafana",
    }.issubset(set(compose["services"].keys()))

    with (PROJECT_ROOT / "k8s" / "monitoring.yaml").open("r", encoding="utf-8") as handle:
        docs = [d for d in yaml.safe_load_all(handle) if d is not None]
    kinds = {d["kind"] for d in docs}
    assert {"ConfigMap", "Deployment", "Service"}.issubset(kinds)
