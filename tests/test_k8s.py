"""Validation tests for Kubernetes manifests under k8s/."""

from __future__ import annotations

import yaml

from src.config import PROJECT_ROOT


def _load_k8s_docs(filename: str) -> list[dict]:
    path = PROJECT_ROOT / "k8s" / filename
    assert path.exists(), f"Missing manifest: {path}"
    with path.open("r", encoding="utf-8") as handle:
        docs = [doc for doc in yaml.safe_load_all(handle) if doc is not None]
    assert docs, f"No YAML documents found in {path}"
    return docs


def test_k8s_manifests_parse_and_target_namespace() -> None:
    ns_doc = _load_k8s_docs("namespace.yaml")[0]
    assert ns_doc["kind"] == "Namespace"
    namespace_name = ns_doc["metadata"]["name"]

    for fname in [
        "configmap.yaml",
        "pvc.yaml",
        "deployment.yaml",
        "service.yaml",
        "api-deployment.yaml",
        "api-service.yaml",
    ]:
        for doc in _load_k8s_docs(fname):
            assert "apiVersion" in doc
            assert "kind" in doc
            assert doc["metadata"]["namespace"] == namespace_name


def test_k8s_deployments_have_probes_and_matching_services() -> None:
    pairs = [
        ("deployment.yaml", "service.yaml", 8501, "/_stcore/health"),
        ("api-deployment.yaml", "api-service.yaml", 8000, "/health"),
    ]
    for dep_file, svc_file, expected_port, expected_health in pairs:
        dep = _load_k8s_docs(dep_file)[0]
        svc = _load_k8s_docs(svc_file)[0]

        pod_spec = dep["spec"]["template"]["spec"]
        assert pod_spec["securityContext"]["runAsNonRoot"] is True
        container = pod_spec["containers"][0]
        assert container["ports"][0]["containerPort"] == expected_port
        assert container["readinessProbe"]["httpGet"]["path"] == expected_health
        assert container["livenessProbe"]["httpGet"]["path"] == expected_health

        pod_labels = dep["spec"]["template"]["metadata"]["labels"]
        assert svc["spec"]["selector"] == pod_labels
        assert svc["spec"]["ports"][0]["targetPort"] == expected_port
