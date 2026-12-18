import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Dict, Tuple

import pytest

from application.preview_quote_use_case import PreviewQuantumQuoteUseCase
from application.query_use_cases import (
    GetBudgetSummaryUseCase,
    GetQuantumArtifactUseCase,
    GetQuantumJobUseCase,
    ListBackendHealthUseCase,
    ListQuantumJobsUseCase,
)
from application.reconcile_unknown_jobs_use_case import (
    ReconcileUnknownSubmissionsUseCase,
)
from application.submit_job_use_case import SubmitQuantumJobUseCase
from domain.backend_health import BackendHealthRecord
from domain.enums import BackendHealthStatus
from infrastructure.http.ops_server import OpsHttpServer
from infrastructure.http.quantum_http_api import QuantumHttpRouter
from infrastructure.observability.prometheus_metrics import PrometheusMetricsSink
from tests.fakes import (
    FakeClock,
    FakeLocalSimulator,
    FakeQpuClient,
    InMemoryArtifactStore,
    InMemoryBackendHealthRepository,
    InMemoryBudgetLedgerRepository,
    InMemoryJobRepository,
)


def _http_request(
    url: str,
    method: str = "GET",
    payload: Dict[str, object] | None = None,
    headers: Dict[str, str] | None = None,
) -> Tuple[int, bytes, Dict[str, str]]:
    req_headers: Dict[str, str] = dict(headers or {})
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return (
                int(resp.status),
                resp.read(),
                {k.lower(): v for k, v in resp.headers.items()},
            )
    except urllib.error.HTTPError as err:
        return (
            int(err.code),
            err.read(),
            {k.lower(): v for k, v in err.headers.items()},
        )


def test_quantum_http_api_budget_health_quote_submit_artifacts_and_metrics() -> None:
    clock = FakeClock()
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository(
        allocated_millicredits=25000,
        max_millicredits_per_job=5000,
    )
    health_repo = InMemoryBackendHealthRepository()
    health_repo.upsert(
        BackendHealthRecord(
            backend_class_id="iqm:garnet",
            status=BackendHealthStatus.HEALTHY,
            latest_chsh_s=2.5234,
            latest_bell_fidelity=0.9102,
            last_probed_at=datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc),
            last_job_id="probe-job-1",
        )
    )
    artifact_store = InMemoryArtifactStore()
    local_sim = FakeLocalSimulator()
    qpu_client = FakeQpuClient(quoted_millicredits=1000)
    metrics = PrometheusMetricsSink(service_version="0.2.0-test")

    submit_job = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifact_store,
        local_simulator=local_sim,
        qpu_client=qpu_client,
        clock=clock,
        metrics=metrics,
        max_local_sim_qubits=16,
        health_repo=health_repo,
    )
    router = QuantumHttpRouter(
        submit_job=submit_job,
        get_job=GetQuantumJobUseCase(job_repo),
        list_jobs=ListQuantumJobsUseCase(job_repo),
        get_budget=GetBudgetSummaryUseCase(budget_repo, clock),
        list_health=ListBackendHealthUseCase(health_repo),
        reconcile_unknown=ReconcileUnknownSubmissionsUseCase(
            job_repo=job_repo,
            budget_repo=budget_repo,
            artifact_store=artifact_store,
            qpu_client=qpu_client,
            clock=clock,
            metrics=metrics,
        ),
        get_artifact=GetQuantumArtifactUseCase(job_repo, artifact_store),
        preview_quote=PreviewQuantumQuoteUseCase(
            budget_repo=budget_repo,
            local_simulator=local_sim,
            qpu_client=qpu_client,
            clock=clock,
        ),
    )

    server = OpsHttpServer(
        host="127.0.0.1",
        port=0,
        service_version="0.2.0-test",
        readiness_check=lambda: True,
        metrics_sink=metrics,
        api_router=router,
    )
    server.start()
    host, port = server.bound_address
    base = f"http://{host}:{port}"

    try:
        status, body, _ = _http_request(f"{base}/api/v1/quantum/budget")
        assert status == 200
        budget = json.loads(body.decode("utf-8"))
        assert budget["millicreditsAllocated"] == 25000
        assert budget["millicreditsRemaining"] == 25000
        assert budget["maxMillicreditsPerJob"] == 5000

        status, body, _ = _http_request(f"{base}/api/v1/quantum/backends/health")
        assert status == 200
        health = json.loads(body.decode("utf-8"))
        assert len(health["backends"]) == 1
        assert health["backends"][0]["backendClassId"] == "iqm:garnet"
        assert health["backends"][0]["latestChshS"] == pytest.approx(2.5234)

        status, body, _ = _http_request(
            f"{base}/api/v1/quantum/jobs/quote",
            method="POST",
            payload={
                "workloadType": "FAIR_TIE_BREAKER",
                "executionTarget": "REAL_QPU",
                "backendClassId": "iqm:garnet",
                "shots": 256,
                "maxMillicreditsLimit": 2000,
            },
        )
        assert status == 200
        quote = json.loads(body.decode("utf-8"))
        assert quote["quotedMillicredits"] == 1000
        assert quote["withinBudget"] is True

        status, body, _ = _http_request(
            f"{base}/api/v1/quantum/jobs",
            method="POST",
            payload={
                "idempotencyKey": "real-qpu-unconfirmed",
                "workloadType": "FAIR_TIE_BREAKER",
                "executionTarget": "REAL_QPU",
                "backendClassId": "iqm:garnet",
                "shots": 256,
                "maxMillicreditsLimit": 2000,
                "confirmQuote": False,
            },
        )
        assert status == 400
        err_payload = json.loads(body.decode("utf-8"))
        assert err_payload["error"] == "quote_confirmation_required"

        status, body, _ = _http_request(
            f"{base}/api/v1/quantum/jobs",
            method="POST",
            payload={
                "idempotencyKey": "local-tie-1",
                "workloadType": "FAIR_TIE_BREAKER",
                "executionTarget": "LOCAL_SIM",
                "shots": 128,
                "anonymizedPayload": {"num_candidates": 3},
            },
            headers={"X-Kinetix-Actor": "staff-alice"},
        )
        assert status == 201
        created = json.loads(body.decode("utf-8"))
        job_id = str(created["jobId"])
        assert created["status"] == "COMPLETED"
        assert created["requestedBy"] == "staff-alice"
        assert created["spentMillicredits"] == 0

        status, body, _ = _http_request(f"{base}/api/v1/quantum/jobs?limit=10")
        assert status == 200
        listing = json.loads(body.decode("utf-8"))
        assert len(listing["jobs"]) == 1
        assert listing["jobs"][0]["jobId"] == job_id

        status, body, _ = _http_request(f"{base}/api/v1/quantum/jobs/{job_id}")
        assert status == 200
        detail = json.loads(body.decode("utf-8"))
        assert detail["jobId"] == job_id
        assert "circuit.qasm" in detail["availableArtifacts"]

        status, body, resp_headers = _http_request(
            f"{base}/api/v1/quantum/jobs/{job_id}/artifacts/circuit.qasm"
        )
        assert status == 200
        assert "OPENQASM" in body.decode("utf-8")
        assert 'filename="circuit.qasm"' in resp_headers.get("content-disposition", "")

        status, _, _ = _http_request(
            f"{base}/api/v1/quantum/jobs/{job_id}/artifacts/..%2Fsecret.txt"
        )
        assert status == 404

        status, body, _ = _http_request(
            f"{base}/api/v1/quantum/jobs/reconcile",
            method="POST",
            payload={"maxJobs": 10},
        )
        assert status == 200
        reconcile = json.loads(body.decode("utf-8"))
        assert reconcile["reconciledCount"] == 0

        status, body, _ = _http_request(f"{base}/metrics")
        assert status == 200
        metrics_text = body.decode("utf-8")
        assert 'route="/api/v1/quantum/jobs/:jobId"' in metrics_text
        assert 'route="/api/v1/quantum/jobs/:jobId/artifacts/:name"' in metrics_text
        assert job_id not in metrics_text
    finally:
        server.stop()
