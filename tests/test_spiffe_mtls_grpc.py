from pathlib import Path

import grpc
import pytest

from application.query_use_cases import (
    GetBudgetSummaryUseCase,
    GetQuantumJobUseCase,
    ListBackendHealthUseCase,
    ListQuantumJobsUseCase,
)
from application.reconcile_unknown_jobs_use_case import (
    ReconcileUnknownSubmissionsUseCase,
)
from application.submit_job_use_case import SubmitQuantumJobUseCase
from domain.spiffe_policy import SpiffeAllowList
from infrastructure.grpc.generated.quantum.v1 import quantum_pb2, quantum_pb2_grpc
from infrastructure.grpc.grpc_server import QuantumGrpcServer
from infrastructure.grpc.quantum_servicer import QuantumGrpcServicer
from infrastructure.observability.prometheus_metrics import PrometheusMetricsSink
from tests.fakes import (
    FakeClock,
    FakeLocalSimulator,
    FakeMetricsSink,
    FakeQpuClient,
    InMemoryArtifactStore,
    InMemoryBackendHealthRepository,
    InMemoryBudgetLedgerRepository,
    InMemoryJobRepository,
)

_PKI_ROOT = Path("tests/fixtures/pki")


def _client_channel(target: str, identity_dir: Path, server_ca: Path) -> grpc.Channel:
    creds = grpc.ssl_channel_credentials(
        root_certificates=server_ca.read_bytes(),
        private_key=(identity_dir / "tls.key").read_bytes(),
        certificate_chain=(identity_dir / "tls.crt").read_bytes(),
    )
    return grpc.secure_channel(target, creds)


def test_mtls_spiffe_per_method_allow_list_enforced_over_wire() -> None:
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository()
    health_repo = InMemoryBackendHealthRepository()
    artifacts = InMemoryArtifactStore()
    clock = FakeClock()
    metrics = FakeMetricsSink()
    qpu = FakeQpuClient()

    servicer = QuantumGrpcServicer(
        submit_job=SubmitQuantumJobUseCase(
            job_repo=job_repo,
            budget_repo=budget_repo,
            artifact_store=artifacts,
            local_simulator=FakeLocalSimulator(),
            qpu_client=qpu,
            clock=clock,
            metrics=metrics,
            max_local_sim_qubits=16,
        ),
        get_job=GetQuantumJobUseCase(job_repo),
        list_jobs=ListQuantumJobsUseCase(job_repo),
        get_budget=GetBudgetSummaryUseCase(budget_repo, clock),
        list_health=ListBackendHealthUseCase(health_repo),
        reconcile_unknown=ReconcileUnknownSubmissionsUseCase(
            job_repo=job_repo,
            budget_repo=budget_repo,
            artifact_store=artifacts,
            qpu_client=qpu,
            clock=clock,
            metrics=metrics,
        ),
    )

    allow_list = SpiffeAllowList.parse(
        raw_trust_domains="kinetix.local",
        raw_allowed_callers=(
            "edge@quantum.v1.QuantumService/SubmitJob,"
            "edge@quantum.v1.QuantumService/GetBudgetSummary,"
            "quantum@grpc.health.v1.Health"
        ),
    )
    prom_metrics = PrometheusMetricsSink(service_version="0.2.0-test")
    server = QuantumGrpcServer(
        host="127.0.0.1",
        port=0,
        pki_dir=_PKI_ROOT / "quantum",
        allow_list=allow_list,
        servicer=servicer,
        metrics_sink=prom_metrics,
    )
    server.start()
    host, port = server.bound_address
    target = f"localhost:{port}"
    server_ca = _PKI_ROOT / "quantum" / "ca.pem"

    try:
        with _client_channel(target, _PKI_ROOT / "edge", server_ca) as ch:
            stub = quantum_pb2_grpc.QuantumServiceStub(ch)
            budget = stub.GetBudgetSummary(quantum_pb2.GetBudgetSummaryRequest())
            assert budget.millicredits_allocated == 25000

            resp = stub.SubmitJob(
                quantum_pb2.SubmitJobRequest(
                    idempotency_key="grpc-edge-1",
                    workload_type=quantum_pb2.WORKLOAD_TYPE_CALIBRATION_PROBE,
                    execution_target=quantum_pb2.EXECUTION_TARGET_LOCAL_SIM,
                    shots=64,
                    requested_by="edge-bff",
                )
            )
            assert resp.job.status == quantum_pb2.JOB_STATUS_COMPLETED
            assert resp.job.outcome == quantum_pb2.JOB_OUTCOME_COMPLETED

            with pytest.raises(grpc.RpcError) as bad_shots:
                stub.SubmitJob(
                    quantum_pb2.SubmitJobRequest(
                        idempotency_key="grpc-edge-bad-shots",
                        workload_type=quantum_pb2.WORKLOAD_TYPE_CALIBRATION_PROBE,
                        execution_target=quantum_pb2.EXECUTION_TARGET_LOCAL_SIM,
                        shots=0,
                        requested_by="edge-bff",
                    )
                )
            assert bad_shots.value.code() == grpc.StatusCode.INVALID_ARGUMENT

            with pytest.raises(grpc.RpcError) as denied_method:
                stub.ListJobs(quantum_pb2.ListJobsRequest(limit=5))
            assert denied_method.value.code() == grpc.StatusCode.PERMISSION_DENIED

        with _client_channel(target, _PKI_ROOT / "review", server_ca) as ch:
            stub = quantum_pb2_grpc.QuantumServiceStub(ch)
            with pytest.raises(grpc.RpcError) as denied_caller:
                stub.GetBudgetSummary(quantum_pb2.GetBudgetSummaryRequest())
            assert denied_caller.value.code() == grpc.StatusCode.PERMISSION_DENIED

        with _client_channel(target, _PKI_ROOT / "cn-only", server_ca) as ch:
            stub = quantum_pb2_grpc.QuantumServiceStub(ch)
            with pytest.raises(grpc.RpcError) as no_spiffe:
                stub.GetBudgetSummary(quantum_pb2.GetBudgetSummaryRequest())
            assert no_spiffe.value.code() == grpc.StatusCode.UNAUTHENTICATED

        with _client_channel(target, _PKI_ROOT / "foreign-edge", server_ca) as ch:
            stub = quantum_pb2_grpc.QuantumServiceStub(ch)
            with pytest.raises(grpc.RpcError) as foreign_err:
                stub.GetBudgetSummary(
                    quantum_pb2.GetBudgetSummaryRequest(),
                    timeout=3.0,
                )
            assert foreign_err.value.code() == grpc.StatusCode.UNAVAILABLE

        metrics_output = prom_metrics.render_latest().decode("utf-8")
        assert (
            'grpc_code="OK",method="/quantum.v1.QuantumService/GetBudgetSummary"'
            in metrics_output
        )
        assert (
            'grpc_code="INVALID_ARGUMENT",method="/quantum.v1.QuantumService/SubmitJob"'
            in metrics_output
        )
        assert 'grpc_code="PERMISSION_DENIED"' in metrics_output
        assert 'grpc_code="UNAUTHENTICATED"' in metrics_output
        assert 'grpc_code="INTERNAL"' not in metrics_output
    finally:
        server.stop(grace_seconds=2)
