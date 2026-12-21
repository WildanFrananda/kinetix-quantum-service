import json
import urllib.error
import urllib.request
from typing import Dict

import pytest

from domain.errors import InvalidConfigurationError
from infrastructure.config.settings import QuantumServiceConfig
from infrastructure.http.ops_server import OpsHttpServer
from infrastructure.observability.prometheus_metrics import PrometheusMetricsSink


def _valid_env() -> Dict[str, str]:
    return {
        "KINETIX_QUANTUM_SERVICE_VERSION": "0.1.0-test",
        "KINETIX_QUANTUM_GRPC_HOST": "0.0.0.0",
        "KINETIX_QUANTUM_GRPC_PORT": "50062",
        "KINETIX_QUANTUM_HTTP_HOST": "0.0.0.0",
        "KINETIX_QUANTUM_HTTP_PORT": "8016",
        "KINETIX_QUANTUM_LOG_LEVEL": "info",
        "KINETIX_QUANTUM_SHUTDOWN_GRACE_SECONDS": "25",
        "KINETIX_PKI_DIR": "/pki",
        "KINETIX_TRUST_DOMAIN": "kinetix.local",
        "KINETIX_GRPC_ALLOWED_CALLERS": "edge@quantum.v1.QuantumService/SubmitJob",
        "DATABASE_URL": "postgresql://u:p@localhost:5432/db",
        "OBJECT_STORE_ENDPOINT": "http://kinetix-object-store:9000",
        "OBJECT_STORE_BUCKET": "quantum",
        "OBJECT_STORE_REGION": "us-east-1",
        "OBJECT_STORE_ACCESS_KEY": "ak",
        "OBJECT_STORE_SECRET_KEY": "sk",
        "OPENQUANTUM_CLIENT_ID": "cid",
        "OPENQUANTUM_CLIENT_SECRET": "csec",
        "OPENQUANTUM_JOB_SUBCATEGORY_ID": "phys:oth",
        "QUANTUM_WINDOW_ALLOCATED_MILLICREDITS": "25000",
        "QUANTUM_MAX_MILLICREDITS_PER_JOB": "1500",
        "QUANTUM_MAX_LOCAL_SIM_QUBITS": "16",
        "WAREHOUSE_GRPC_URL": "kinetix-warehouse-grpc:50051",
        "MATCHING_GRPC_URL": "kinetix-matching-service:50053",
    }


def test_config_fails_fast_on_missing_secrets_and_excessive_qubit_cap() -> None:
    env = _valid_env()
    cfg = QuantumServiceConfig.from_env(env)
    assert cfg.grpc_port == 50062
    assert cfg.http_port == 8016
    assert cfg.object_store_bucket == "quantum"

    missing_secret = dict(env)
    del missing_secret["OPENQUANTUM_CLIENT_SECRET"]
    with pytest.raises(InvalidConfigurationError, match="OPENQUANTUM_CLIENT_SECRET"):
        QuantumServiceConfig.from_env(missing_secret)

    too_many_qubits = dict(env)
    too_many_qubits["QUANTUM_MAX_LOCAL_SIM_QUBITS"] = "20"
    with pytest.raises(InvalidConfigurationError, match="ceiling 16"):
        QuantumServiceConfig.from_env(too_many_qubits)


def test_ops_http_server_exposes_health_readiness_and_prometheus_metrics() -> None:
    ready_flag = {"ready": True}
    metrics = PrometheusMetricsSink(service_version="0.1.0-test")
    server = OpsHttpServer(
        host="127.0.0.1",
        port=0,
        service_version="0.1.0-test",
        readiness_check=lambda: ready_flag["ready"],
        metrics_sink=metrics,
    )
    server.start()
    host, port = server.bound_address
    base_url = f"http://{host}:{port}"

    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=3) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["status"] == "ok"
            assert body["version"] == "0.1.0-test"

        with urllib.request.urlopen(f"{base_url}/health/ready", timeout=3) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["status"] == "ready"

        ready_flag["ready"] = False
        with pytest.raises(urllib.error.HTTPError) as not_ready:
            urllib.request.urlopen(f"{base_url}/health/ready", timeout=3)
        assert not_ready.value.code == 503

        with urllib.request.urlopen(f"{base_url}/metrics", timeout=3) as resp:
            assert resp.status == 200
            text = resp.read().decode("utf-8")
            assert (
                'kinetix_build_info{service="kinetix-quantum-service",version="0.1.0-test"} 1.0'
                in text
            )
            assert 'kinetix_http_requests_total{method="GET",route="/health",status="200"}' in text
            assert 'kinetix_http_request_duration_seconds_count{method="GET",route="/health"}' in text
            assert (
                'kinetix_grpc_server_calls_total{grpc_code="OK",method="/grpc.health.v1.Health/Check"} 0.0'
                in text
            )
    finally:
        server.stop()
