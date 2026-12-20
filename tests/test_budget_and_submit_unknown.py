from application.ports.qpu_client import QpuJobLookup
from application.reconcile_unknown_jobs_use_case import (
    ReconcileUnknownSubmissionsUseCase,
)
from application.submit_job_use_case import (
    SubmitQuantumJobCommand,
    SubmitQuantumJobUseCase,
)
from domain.enums import ExecutionTarget, JobOutcome, JobStatus, WorkloadType
from tests.fakes import (
    FakeClock,
    FakeLocalSimulator,
    FakeMetricsSink,
    FakeQpuClient,
    InMemoryArtifactStore,
    InMemoryBudgetLedgerRepository,
    InMemoryJobRepository,
)


def _build_use_cases(
    qpu_client: FakeQpuClient,
    num_qubits: int = 2,
    allocated_millicredits: int = 25000,
    max_per_job: int = 1500,
    max_local_sim_qubits: int = 16,
) -> tuple[
    SubmitQuantumJobUseCase,
    ReconcileUnknownSubmissionsUseCase,
    InMemoryJobRepository,
    InMemoryBudgetLedgerRepository,
    InMemoryArtifactStore,
    FakeClock,
]:
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository(
        allocated_millicredits=allocated_millicredits,
        max_millicredits_per_job=max_per_job,
    )
    artifacts = InMemoryArtifactStore()
    clock = FakeClock()
    metrics = FakeMetricsSink()
    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        local_simulator=FakeLocalSimulator(num_qubits=num_qubits),
        qpu_client=qpu_client,
        clock=clock,
        metrics=metrics,
        max_local_sim_qubits=max_local_sim_qubits,
    )
    reconcile_uc = ReconcileUnknownSubmissionsUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        qpu_client=qpu_client,
        clock=clock,
        metrics=metrics,
    )
    return submit_uc, reconcile_uc, job_repo, budget_repo, artifacts, clock


def test_local_sim_spends_zero_credits_and_archives_artifacts() -> None:
    qpu = FakeQpuClient()
    submit_uc, _, _, budget_repo, artifacts, clock = _build_use_cases(qpu)

    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="idem-local-1",
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=256,
            max_millicredits_limit=0,
            anonymized_payload_json="{}",
            requested_by="staff-1",
        )
    )

    assert job.status is JobStatus.COMPLETED
    assert job.outcome is JobOutcome.COMPLETED
    assert job.spent_millicredits == 0
    assert qpu.submit_calls == 0
    assert f"{job.artifact_prefix}/circuit.ll" in artifacts.objects
    assert f"{job.artifact_prefix}/circuit.qasm" in artifacts.objects
    assert f"{job.artifact_prefix}/result.json" in artifacts.objects
    window = budget_repo.get_or_create_active_window(clock.now())
    assert window.millicredits_spent == 0
    assert window.millicredits_reserved == 0


def test_local_sim_rejects_circuit_exceeding_max_local_sim_qubits() -> None:
    qpu = FakeQpuClient()
    submit_uc, _, _, _, _, _ = _build_use_cases(
        qpu,
        num_qubits=17,
        max_local_sim_qubits=16,
    )

    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="idem-too-wide",
            workload_type=WorkloadType.MATCHING_DISPATCH_QAOA,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=128,
            max_millicredits_limit=0,
            anonymized_payload_json="{}",
            requested_by="staff-1",
        )
    )

    assert job.status is JobStatus.FAILED
    assert job.outcome is JobOutcome.FAILED
    assert job.error_code == "LOCAL_SIM_QUBIT_LIMIT_EXCEEDED"


def test_real_qpu_blocks_quote_above_max_credits_and_releases_reservation() -> None:
    qpu = FakeQpuClient(quoted_millicredits=4000)
    submit_uc, _, _, budget_repo, _, clock = _build_use_cases(qpu, max_per_job=1500)

    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="idem-over-quote",
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="aqt:ibex-q1",
            shots=256,
            max_millicredits_limit=1500,
            anonymized_payload_json="{}",
            requested_by="staff-1",
        )
    )

    assert job.status is JobStatus.BUDGET_EXCEEDED
    assert job.outcome is JobOutcome.BUDGET_EXCEEDED
    assert job.quoted_millicredits == 4000
    assert qpu.submit_calls == 0
    window = budget_repo.get_or_create_active_window(clock.now())
    assert window.millicredits_reserved == 0
    assert window.millicredits_spent == 0
    assert window.millicredits_remaining == 25000


def test_real_qpu_blocks_request_exceeding_per_job_cap() -> None:
    qpu = FakeQpuClient(quoted_millicredits=1000)
    submit_uc, _, _, budget_repo, _, clock = _build_use_cases(qpu, max_per_job=1500)

    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="idem-over-cap",
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=256,
            max_millicredits_limit=5000,
            anonymized_payload_json="{}",
            requested_by="staff-1",
        )
    )

    assert job.status is JobStatus.BUDGET_EXCEEDED
    assert job.outcome is JobOutcome.BUDGET_EXCEEDED
    assert qpu.submit_calls == 0
    window = budget_repo.get_or_create_active_window(clock.now())
    assert window.millicredits_reserved == 0


def test_real_qpu_commits_exact_quoted_cost_and_releases_unused_headroom() -> None:
    qpu = FakeQpuClient(quoted_millicredits=1000)
    submit_uc, _, _, budget_repo, _, clock = _build_use_cases(qpu, max_per_job=1500)

    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="idem-garnet-ok",
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=256,
            max_millicredits_limit=1500,
            anonymized_payload_json="{}",
            requested_by="staff-1",
        )
    )

    assert job.status is JobStatus.SUBMITTED
    assert job.openquantum_job_id == "oq-job-123"
    assert job.spent_millicredits == 1000
    assert qpu.submit_calls == 1
    window = budget_repo.get_or_create_active_window(clock.now())
    assert window.millicredits_reserved == 0
    assert window.millicredits_spent == 1000
    assert window.millicredits_remaining == 24000

    duplicate = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="idem-garnet-ok",
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=256,
            max_millicredits_limit=1500,
            anonymized_payload_json="{}",
            requested_by="staff-1",
        )
    )
    assert duplicate.job_id == job.job_id
    assert qpu.submit_calls == 1


def test_submit_timeout_transitions_to_submit_unknown_without_retry_and_reconciles_completed() -> None:
    qpu = FakeQpuClient(quoted_millicredits=1000, submit_timeout=True)
    submit_uc, reconcile_uc, job_repo, budget_repo, artifacts, clock = _build_use_cases(
        qpu,
        max_per_job=1500,
    )

    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="idem-timeout-1",
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=256,
            max_millicredits_limit=1500,
            anonymized_payload_json="{}",
            requested_by="staff-1",
        )
    )

    assert job.status is JobStatus.SUBMIT_UNKNOWN
    assert job.outcome is JobOutcome.SUBMIT_UNKNOWN
    assert qpu.submit_calls == 1

    window_before = budget_repo.get_or_create_active_window(clock.now())
    assert window_before.millicredits_reserved == 0
    assert window_before.millicredits_spent == 1000

    qpu.remote_jobs[f"kinetix-{job.job_id}"] = QpuJobLookup(
        openquantum_job_id="oq-recovered-99",
        name=f"kinetix-{job.job_id}",
        status="Completed",
        counts={"00": 124, "11": 108, "10": 18, "01": 6},
        calibration_json='{"backend":"iqm:garnet"}',
    )
    reconciled = reconcile_uc.execute(max_jobs=10)

    assert reconciled.reconciled_count == 1
    assert reconciled.still_unknown_count == 0
    assert reconciled.resolved_job_ids == [job.job_id]

    updated = job_repo.get_by_id(job.job_id)
    assert updated is not None
    assert updated.status is JobStatus.COMPLETED
    assert updated.outcome is JobOutcome.COMPLETED
    assert updated.openquantum_job_id == "oq-recovered-99"
    assert updated.spent_millicredits == 1000
    assert f"{job.artifact_prefix}/calibration.json" in artifacts.objects

    window_after = budget_repo.get_or_create_active_window(clock.now())
    assert window_after.millicredits_reserved == 0
    assert window_after.millicredits_spent == 1000


def test_reconcile_releases_reservation_when_job_never_reached_openquantum() -> None:
    qpu = FakeQpuClient(quoted_millicredits=1000, submit_timeout=True)
    submit_uc, reconcile_uc, job_repo, budget_repo, _, clock = _build_use_cases(qpu)

    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="idem-timeout-missing",
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=256,
            max_millicredits_limit=1500,
            anonymized_payload_json="{}",
            requested_by="staff-1",
        )
    )
    assert job.status is JobStatus.SUBMIT_UNKNOWN

    reconciled = reconcile_uc.execute(max_jobs=10)
    assert reconciled.reconciled_count == 1

    updated = job_repo.get_by_id(job.job_id)
    assert updated is not None
    assert updated.status is JobStatus.FAILED
    assert updated.error_code == "SUBMIT_NOT_FOUND_ON_RECONCILE"

    window_after = budget_repo.get_or_create_active_window(clock.now())
    assert window_after.millicredits_reserved == 0
    assert window_after.millicredits_spent == 0
