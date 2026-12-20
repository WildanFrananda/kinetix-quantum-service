import json
import math
from pathlib import Path

import pytest

from application.submit_job_use_case import (
    SubmitQuantumJobCommand,
    SubmitQuantumJobUseCase,
)
from domain.calibration_probe import CalibrationProbeEvaluator, ChshBasisCounts
from domain.enums import (
    BackendHealthStatus,
    ExecutionTarget,
    JobOutcome,
    JobStatus,
    WorkloadType,
)
from domain.errors import QuantumDomainError
from domain.fair_tie_breaker import FairTieBreakerEvaluator
from infrastructure.compiler.qdk_adapter import QdkLocalSimulatorAdapter
from infrastructure.compiler.qir_transpiler import QirBaseToOpenQasmTranspiler
from tests.fakes import (
    FakeClock,
    FakeMetricsSink,
    FakeQpuClient,
    InMemoryArtifactStore,
    InMemoryBackendHealthRepository,
    InMemoryBudgetLedgerRepository,
    InMemoryJobRepository,
)


def test_local_qdk_calibration_probe_violates_bell_inequality_near_tsirelson_bound() -> None:
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository()
    health_repo = InMemoryBackendHealthRepository()
    artifacts = InMemoryArtifactStore()
    clock = FakeClock()
    metrics = FakeMetricsSink()
    local_sim = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )

    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        local_simulator=local_sim,
        qpu_client=FakeQpuClient(),
        clock=clock,
        metrics=metrics,
        max_local_sim_qubits=16,
        health_repo=health_repo,
    )

    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q1-local-chsh-1",
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=2048,
            max_millicredits_limit=0,
            anonymized_payload_json='{"include_ghz4": true}',
            requested_by="qa-probe",
        )
    )

    assert job.status is JobStatus.COMPLETED
    assert job.outcome is JobOutcome.COMPLETED
    assert job.spent_millicredits == 0

    parsed = json.loads(job.metrics_json)
    assert parsed["bell_fidelity"] == 1.0
    assert parsed["ghz4_fidelity"] == 1.0
    assert parsed["violates_bell_inequality"] is True
    assert math.isclose(parsed["chsh_abs_s"], 2.0 * math.sqrt(2.0), abs_tol=0.18)
    assert parsed["health_status"] == BackendHealthStatus.HEALTHY.value

    health_records = health_repo.list_all()
    assert len(health_records) == 1
    assert health_records[0].backend_class_id == "local:qdk"
    assert health_records[0].status is BackendHealthStatus.HEALTHY
    assert health_records[0].latest_chsh_s is not None
    assert health_records[0].latest_chsh_s > 2.5

    for label in ("bell", "ghz4", "chsh_ab", "chsh_ab_prime", "chsh_a_prime_b", "chsh_a_prime_b_prime"):
        assert f"{job.artifact_prefix}/{label}.ll" in artifacts.objects
        assert f"{job.artifact_prefix}/{label}.qasm" in artifacts.objects
    assert f"{job.artifact_prefix}/result.json" in artifacts.objects


def test_local_qdk_fair_tie_breaker_uses_unbiased_rejection_sampling_for_non_power_of_two() -> None:
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository()
    health_repo = InMemoryBackendHealthRepository()
    artifacts = InMemoryArtifactStore()
    clock = FakeClock()
    metrics = FakeMetricsSink()
    local_sim = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )

    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        local_simulator=local_sim,
        qpu_client=FakeQpuClient(),
        clock=clock,
        metrics=metrics,
        max_local_sim_qubits=16,
        health_repo=health_repo,
    )

    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q1-local-tie-5",
            workload_type=WorkloadType.FAIR_TIE_BREAKER,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=1024,
            max_millicredits_limit=0,
            anonymized_payload_json='{"num_candidates": 5}',
            requested_by="matching-tie",
        )
    )

    assert job.status is JobStatus.COMPLETED
    assert job.outcome is JobOutcome.COMPLETED
    parsed = json.loads(job.metrics_json)
    assert parsed["num_candidates"] == 5
    assert parsed["num_bits"] == 3
    assert 0 <= parsed["selected_candidate_index"] < 5
    assert parsed["accepted_samples"] + parsed["rejected_samples"] == 1024
    assert math.isclose(parsed["rejection_rate"], 3.0 / 8.0, abs_tol=0.08)
    assert parsed["empirical_entropy_bits"] > 2.20


def test_calibration_probe_real_qpu_checks_aggregate_quote_before_submitting_any_circuit() -> None:
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository(
        allocated_millicredits=25000,
        max_millicredits_per_job=6000,
    )
    health_repo = InMemoryBackendHealthRepository()
    artifacts = InMemoryArtifactStore()
    clock = FakeClock()
    metrics = FakeMetricsSink()
    qpu = FakeQpuClient(quoted_millicredits=1000)
    local_sim = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )

    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        local_simulator=local_sim,
        qpu_client=qpu,
        clock=clock,
        metrics=metrics,
        max_local_sim_qubits=16,
        health_repo=health_repo,
    )

    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q1-qpu-overbudget",
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=256,
            max_millicredits_limit=4000,
            anonymized_payload_json='{"include_ghz4": true}',
            requested_by="ops-staff",
        )
    )

    assert job.status is JobStatus.BUDGET_EXCEEDED
    assert job.outcome is JobOutcome.BUDGET_EXCEEDED
    assert job.quoted_millicredits == 6000
    assert qpu.submit_calls == 0
    window = budget_repo.get_or_create_active_window(clock.now())
    assert window.millicredits_reserved == 0
    assert window.millicredits_spent == 0


def test_calibration_evaluator_health_classification_and_tie_breaker_validation() -> None:
    cal = CalibrationProbeEvaluator()
    degraded = cal.evaluate(
        bell_counts={"00": 95, "11": 95, "01": 33, "10": 33},
        basis_counts=ChshBasisCounts(
            ab={"00": 85, "11": 85, "01": 43, "10": 43},
            ab_prime={"00": 85, "11": 85, "01": 43, "10": 43},
            a_prime_b={"00": 85, "11": 85, "01": 43, "10": 43},
            a_prime_b_prime={"00": 43, "11": 43, "01": 85, "10": 85},
        ),
        shots_per_circuit=256,
    )
    assert degraded.violates_bell_inequality is False
    assert degraded.health_status is BackendHealthStatus.DEGRADED

    tie = FairTieBreakerEvaluator()
    with pytest.raises(QuantumDomainError):
        tie.required_bits(1)
    with pytest.raises(QuantumDomainError):
        tie.evaluate_shots(num_candidates=3, shot_bitstrings=["11", "11"])

    audited = tie.evaluate_from_counts(
        num_candidates=3,
        counts={"00": 30, "01": 35, "10": 32, "11": 31},
        audit_seed_id="oq-job-audit-1",
    )
    assert 0 <= audited.selected_candidate_index < 3
    assert audited.accepted_samples == 97
    assert audited.rejected_samples == 31
