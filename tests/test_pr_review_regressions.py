import json
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import pytest

from application.ports.local_simulator import LocalSimulationResult
from application.ports.qaoa_optimizer import QaoaOptimizerPort, QaoaWarmStartResult
from application.ports.qpu_client import QpuJobLookup, QpuQuote, QpuSubmissionReceipt
from application.preview_quote_use_case import (
    PreviewQuantumQuoteCommand,
    PreviewQuantumQuoteUseCase,
)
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
from application.submit_job_use_case import (
    SubmitQuantumJobCommand,
    SubmitQuantumJobUseCase,
)
from domain.enums import ExecutionTarget, JobOutcome, JobStatus, WorkloadType
from domain.errors import QpuUnavailableError, QuantumDomainError, SubmitUnknownError
from domain.frozen_angles import FrozenQaoaAngles
from domain.grover_promo_search import GroverPromoEvaluator, PromoStackProblem
from domain.ising_model import IsingHamiltonian
from domain.matching_dispatch import (
    AnonymizedCourierNode,
    AnonymizedOrderNode,
    MatchingDispatchEvaluator,
    MatchingDispatchProblem,
)
from domain.warehouse_wave import WarehouseWaveProblem
from infrastructure.compiler.qdk_adapter import QdkLocalSimulatorAdapter
from infrastructure.compiler.qir_transpiler import QirBaseToOpenQasmTranspiler
from infrastructure.http.ops_server import OpsHttpServer
from infrastructure.http.quantum_http_api import QuantumHttpRouter
from infrastructure.observability.prometheus_metrics import PrometheusMetricsSink
from infrastructure.qpu.openquantum_adapter import OpenQuantumQpuAdapter
from tests.fakes import (
    FakeClock,
    FakeLocalSimulator,
    FakeMetricsSink,
    FakeQpuClient,
    InMemoryArtifactStore,
    InMemoryBackendHealthRepository,
    InMemoryBudgetLedgerRepository,
    InMemoryFrozenAngleRepository,
    InMemoryJobRepository,
)


class _FakeQaoaOptimizer(QaoaOptimizerPort):
    def optimize(
        self,
        hamiltonian: IsingHamiltonian,
        depth_p: int,
    ) -> QaoaWarmStartResult:
        return QaoaWarmStartResult(
            gammas=tuple(0.5 for _ in range(depth_p)),
            betas=tuple(0.25 for _ in range(depth_p)),
            predicted_energy=-1.0,
            optimizer_evaluations=5,
            duration_seconds=0.01,
        )


class _FailingArtifactStore(InMemoryArtifactStore):
    def put_text(self, key: str, content: str, content_type: str) -> str:
        raise RuntimeError("Simulated S3 outage")


class _FixedCountsSimulator(FakeLocalSimulator):
    def __init__(self, bitstrings: Tuple[str, ...]) -> None:
        super().__init__(num_qubits=2)
        self._bitstrings = bitstrings

    def simulate_entrypoint(
        self,
        entrypoint: str,
        shots: int,
    ) -> LocalSimulationResult:
        counts: Dict[str, int] = {}
        for bits in self._bitstrings:
            counts[bits] = counts.get(bits, 0) + 1
        return LocalSimulationResult(
            counts=counts,
            raw_bitstrings=self._bitstrings,
            duration_seconds=0.005,
        )


class _PartialCalibrationQpuClient(FakeQpuClient):
    def __init__(self, fail_after: int, use_timeout: bool) -> None:
        super().__init__(quoted_millicredits=200)
        self._fail_after = fail_after
        self._use_timeout = use_timeout

    def submit_prepared(self, quote: QpuQuote) -> QpuSubmissionReceipt:
        self.submit_calls += 1
        if self.submit_calls > self._fail_after:
            if self._use_timeout:
                raise SubmitUnknownError("Simulated mid-probe timeout")
            raise QpuUnavailableError("Simulated mid-probe rejection")
        return QpuSubmissionReceipt(
            openquantum_job_id=f"oq-cal-{self.submit_calls}",
            status="Queued",
        )


def test_grover_qsharp_oracle_handles_forbidden_and_exclusion_on_same_qubit() -> None:
    adapter = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )
    problem = PromoStackProblem(
        num_promos=2,
        required_indices=(1,),
        forbidden_indices=(0,),
        exclusions=((0, 1),),
        iterations=1,
    )
    evaluator = GroverPromoEvaluator()
    baseline = evaluator.solve_classical_baseline(problem)
    assert baseline.valid_bitstrings == ("01",)
    assert baseline.optimal_iterations == 1

    entrypoint = evaluator.build_qsharp_entrypoint(problem, 1)
    sim = adapter.simulate_entrypoint(entrypoint, shots=128)
    metrics = evaluator.evaluate(problem, baseline, 1, sim.counts)
    assert metrics.top_bitstring == "01"
    assert metrics.valid_stack_probability == pytest.approx(1.0)


def test_grover_rejects_duplicate_indices_and_uses_zero_iterations_when_majority_valid() -> None:
    with pytest.raises(QuantumDomainError):
        PromoStackProblem(
            num_promos=3,
            required_indices=(0, 0),
            forbidden_indices=(),
            exclusions=(),
        )
    with pytest.raises(QuantumDomainError):
        PromoStackProblem(
            num_promos=3,
            required_indices=(),
            forbidden_indices=(1, 1),
            exclusions=(),
        )

    majority_problem = PromoStackProblem(
        num_promos=2,
        required_indices=(),
        forbidden_indices=(),
        exclusions=((0, 1),),
    )
    evaluator = GroverPromoEvaluator()
    baseline = evaluator.solve_classical_baseline(majority_problem)
    assert baseline.solution_count == 3
    assert baseline.optimal_iterations == 0

    adapter = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository()
    artifacts = InMemoryArtifactStore()
    clock = FakeClock()
    metrics_sink = FakeMetricsSink()
    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        local_simulator=adapter,
        qpu_client=FakeQpuClient(),
        clock=clock,
        metrics=metrics_sink,
        max_local_sim_qubits=16,
    )
    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="grover-zero-iter",
            workload_type=WorkloadType.GROVER_PROMO_SEARCH,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="local:qdk",
            shots=256,
            max_millicredits_limit=0,
            anonymized_payload_json=json.dumps(
                {
                    "num_promos": 2,
                    "required_indices": [],
                    "forbidden_indices": [],
                    "exclusions": [[0, 1]],
                    "include_resource_estimate": False,
                }
            ),
            requested_by="qa",
        )
    )
    assert job.status is JobStatus.COMPLETED
    result = json.loads(job.metrics_json)
    assert result["iterations"] == 0
    assert result["valid_stack_probability"] > 0.6


def test_grover_enforces_classical_baseline_cap_before_enumeration() -> None:
    job_repo = InMemoryJobRepository()
    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=InMemoryBudgetLedgerRepository(),
        artifact_store=InMemoryArtifactStore(),
        local_simulator=FakeLocalSimulator(),
        qpu_client=FakeQpuClient(),
        clock=FakeClock(),
        metrics=FakeMetricsSink(),
        max_local_sim_qubits=16,
    )
    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="grover-too-wide-qpu",
            workload_type=WorkloadType.GROVER_PROMO_SEARCH,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=64,
            max_millicredits_limit=1000,
            anonymized_payload_json=json.dumps({"num_promos": 40}),
            requested_by="qa",
        )
    )
    assert job.status is JobStatus.FAILED
    assert job.error_code == "QUBIT_LIMIT_EXCEEDED"


def test_warehouse_and_matching_payload_options_validation_and_greedy_infeasible() -> None:
    wave = WarehouseWaveProblem.from_payload_json(
        json.dumps(
            {
                "depth_p": 2,
                "reuse_frozen_angles": False,
                "wait_for_qpu_result": False,
            }
        )
    )
    assert len(wave.tasks) == 6
    assert wave.depth_p == 2
    assert wave.reuse_frozen_angles is False
    assert wave.wait_for_qpu_result is False

    with pytest.raises(QuantumDomainError):
        WarehouseWaveProblem.from_payload_json(
            json.dumps({"coupling_edges": [[0, 99]]})
        )
    with pytest.raises(QuantumDomainError):
        WarehouseWaveProblem.from_payload_json(
            json.dumps({"coupling_edges": [[1, 1]]})
        )

    matching = MatchingDispatchProblem.from_payload_json(
        json.dumps(
            {
                "depth_p": 3,
                "reuse_frozen_angles": False,
                "wait_for_qpu_result": False,
                "lambda_order": 4.5,
            }
        )
    )
    assert len(matching.orders) == 3
    assert matching.depth_p == 3
    assert matching.lambda_order == pytest.approx(4.5)
    assert matching.wait_for_qpu_result is False

    with pytest.raises(QuantumDomainError):
        MatchingDispatchProblem.from_payload_json(
            json.dumps({"orders": ["bad"], "couriers": []})
        )
    with pytest.raises(QuantumDomainError):
        MatchingDispatchProblem.from_payload_json(
            json.dumps(
                {
                    "orders": [{"order_index": 1}, {"order_index": 2}],
                    "couriers": [
                        {"current_lat": 0.0, "current_lon": 0.0},
                        {"current_lat": 0.0, "current_lon": 0.1},
                    ],
                }
            )
        )

    deadlock_problem = MatchingDispatchProblem(
        orders=(
            AnonymizedOrderNode(101, 1.0, 0.0, 0.0),
            AnonymizedOrderNode(202, 10.0, 0.0, 0.0),
        ),
        couriers=(
            AnonymizedCourierNode(301, 10.0, 0.0, 0.0),
            AnonymizedCourierNode(402, 1.0, 0.0, 0.01),
        ),
        lambda_order=2.0,
        lambda_courier=2.0,
        lambda_capacity=3.0,
        depth_p=1,
        workload_key="deadlock-test",
    )
    evaluator = MatchingDispatchEvaluator()
    metrics = evaluator.evaluate(
        problem=deadlock_problem,
        counts={"0110": 100},
        gammas=(0.5,),
        betas=(0.25,),
        reused_frozen_angles=False,
    )
    assert metrics.greedy_fifo is None
    assert metrics.distance_gain_over_greedy_km is None
    assert metrics.hungarian_exact.assignments == ((101, 402), (202, 301))
    assert metrics.best_feasible_qaoa is not None
    assert metrics.best_feasible_qaoa.assignments == ((101, 402), (202, 301))


def test_qaoa_pre_submission_failure_releases_budget_and_definite_rejection_refunds() -> None:
    clock = FakeClock()
    budget_repo = InMemoryBudgetLedgerRepository(
        allocated_millicredits=25000,
        max_millicredits_per_job=2000,
    )
    job_repo = InMemoryJobRepository()
    frozen_repo = InMemoryFrozenAngleRepository()
    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=_FailingArtifactStore(),
        local_simulator=FakeLocalSimulator(num_qubits=6),
        qpu_client=FakeQpuClient(quoted_millicredits=800),
        clock=clock,
        metrics=FakeMetricsSink(),
        max_local_sim_qubits=16,
        frozen_angle_repo=frozen_repo,
        qaoa_optimizer=_FakeQaoaOptimizer(),
    )
    failed_pre = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="wh-pre-fail",
            workload_type=WorkloadType.WAREHOUSE_WAVE_QAOA,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=128,
            max_millicredits_limit=1500,
            anonymized_payload_json="{}",
            requested_by="qa",
        )
    )
    assert failed_pre.status is JobStatus.FAILED
    assert failed_pre.error_code == "PRE_SUBMISSION_ERROR"
    assert failed_pre.num_qubits == 6
    window_after_pre = budget_repo.get_or_create_active_window(clock.now())
    assert window_after_pre.millicredits_reserved == 0
    assert window_after_pre.millicredits_spent == 0

    submit_reject = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=InMemoryArtifactStore(),
        local_simulator=FakeLocalSimulator(num_qubits=9),
        qpu_client=FakeQpuClient(quoted_millicredits=900, fail_submit=True),
        clock=clock,
        metrics=FakeMetricsSink(),
        max_local_sim_qubits=16,
        frozen_angle_repo=frozen_repo,
        qaoa_optimizer=_FakeQaoaOptimizer(),
    )
    rejected = submit_reject.execute(
        SubmitQuantumJobCommand(
            idempotency_key="match-reject",
            workload_type=WorkloadType.MATCHING_DISPATCH_QAOA,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="aqt:ibex-q1",
            shots=128,
            max_millicredits_limit=1500,
            anonymized_payload_json="{}",
            requested_by="qa",
        )
    )
    assert rejected.status is JobStatus.FAILED
    assert rejected.error_code == "QPU_UNAVAILABLE"
    assert rejected.spent_millicredits == 0
    assert rejected.num_qubits == 9
    window_after_reject = budget_repo.get_or_create_active_window(clock.now())
    assert window_after_reject.millicredits_reserved == 0
    assert window_after_reject.millicredits_spent == 0


def test_warehouse_real_qpu_with_frozen_angles_skips_local_sim_qubit_cap_and_deferred_continuation() -> None:
    clock = FakeClock()
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository(
        allocated_millicredits=25000,
        max_millicredits_per_job=2000,
    )
    artifacts = InMemoryArtifactStore()
    frozen_repo = InMemoryFrozenAngleRepository()
    frozen_repo.save(
        FrozenQaoaAngles(
            angle_id="frozen-1",
            workload_key="warehouse-wave-6q-lattice",
            depth_p=1,
            gammas=(0.5,),
            betas=(0.25,),
            approximation_ratio=0.95,
            calibrated_backend_id="local:qdk",
            created_at=clock.now(),
        )
    )
    qpu = FakeQpuClient(quoted_millicredits=700)
    metrics_sink = FakeMetricsSink()
    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        local_simulator=FakeLocalSimulator(num_qubits=6),
        qpu_client=qpu,
        clock=clock,
        metrics=metrics_sink,
        max_local_sim_qubits=4,
        frozen_angle_repo=frozen_repo,
        qaoa_optimizer=_FakeQaoaOptimizer(),
    )
    submitted = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="wh-deferred-1",
            workload_type=WorkloadType.WAREHOUSE_WAVE_QAOA,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=128,
            max_millicredits_limit=1500,
            anonymized_payload_json=json.dumps({"wait_for_qpu_result": False}),
            requested_by="qa",
        )
    )
    assert submitted.status is JobStatus.SUBMITTED
    assert submitted.openquantum_job_id == "oq-job-123"
    assert qpu.submit_calls == 1

    qpu.remote_jobs["kinetix-wh-deferred"] = QpuJobLookup(
        openquantum_job_id="oq-job-123",
        name=f"kinetix-{submitted.job_id}",
        status="Completed",
        counts={"001100": 64, "110011": 64},
        calibration_json='{"backend":"iqm:garnet"}',
    )
    reconcile_uc = ReconcileUnknownSubmissionsUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        qpu_client=qpu,
        clock=clock,
        metrics=metrics_sink,
        frozen_angle_repo=frozen_repo,
    )
    rec = reconcile_uc.execute(max_jobs=10)
    assert rec.reconciled_count == 1
    assert submitted.job_id in rec.resolved_job_ids
    assert qpu.submit_calls == 1

    completed = job_repo.get_by_id(submitted.job_id)
    assert completed is not None
    assert completed.status is JobStatus.COMPLETED
    parsed = json.loads(completed.metrics_json)
    assert parsed["reused_frozen_angles"] is True
    assert parsed["num_tasks"] == 6


def test_fair_tie_breaker_rejection_exhaustion_empty_counts_and_deferred_polling() -> None:
    clock = FakeClock()
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository()
    artifacts = InMemoryArtifactStore()
    qpu = FakeQpuClient(quoted_millicredits=500)

    submit_local = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        local_simulator=_FixedCountsSimulator(("11", "11", "11")),
        qpu_client=qpu,
        clock=clock,
        metrics=FakeMetricsSink(),
        max_local_sim_qubits=16,
    )
    exhausted = submit_local.execute(
        SubmitQuantumJobCommand(
            idempotency_key="tie-exhausted",
            workload_type=WorkloadType.FAIR_TIE_BREAKER,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="local:qdk",
            shots=3,
            max_millicredits_limit=0,
            anonymized_payload_json=json.dumps({"num_candidates": 3}),
            requested_by="qa",
        )
    )
    assert exhausted.status is JobStatus.FAILED
    assert exhausted.error_code == "REJECTION_EXHAUSTED"

    qpu.lookup_unavailable = True
    deferred = submit_local.execute(
        SubmitQuantumJobCommand(
            idempotency_key="tie-poll-deferred",
            workload_type=WorkloadType.FAIR_TIE_BREAKER,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=64,
            max_millicredits_limit=1000,
            anonymized_payload_json=json.dumps({"num_candidates": 3}),
            requested_by="qa",
        )
    )
    assert deferred.status is JobStatus.RUNNING_ON_QPU
    assert deferred.error_code == "QPU_POLL_DEFERRED"

    qpu.lookup_unavailable = False
    qpu.remote_jobs["empty-tie"] = QpuJobLookup(
        openquantum_job_id="oq-job-123",
        name="empty-tie",
        status="Completed",
        counts={},
        calibration_json=None,
    )
    empty_res = submit_local.execute(
        SubmitQuantumJobCommand(
            idempotency_key="tie-empty-counts",
            workload_type=WorkloadType.FAIR_TIE_BREAKER,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=64,
            max_millicredits_limit=1000,
            anonymized_payload_json=json.dumps({"num_candidates": 3}),
            requested_by="qa",
        )
    )
    assert empty_res.status is JobStatus.FAILED
    assert empty_res.error_code == "QPU_RESULT_UNAVAILABLE"

    qpu.remote_jobs["empty-tie"] = QpuJobLookup(
        openquantum_job_id="oq-job-123",
        name="failed-tie",
        status="Failed",
        counts=None,
        calibration_json=None,
    )
    terminal_fail = submit_local.execute(
        SubmitQuantumJobCommand(
            idempotency_key="tie-remote-failed",
            workload_type=WorkloadType.FAIR_TIE_BREAKER,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=64,
            max_millicredits_limit=1000,
            anonymized_payload_json=json.dumps({"num_candidates": 3}),
            requested_by="qa",
        )
    )
    assert terminal_fail.status is JobStatus.FAILED
    assert terminal_fail.error_code == "QPU_JOB_FAILED"


def test_calibration_probe_partial_submit_unknown_reconciles_suffixed_circuits() -> None:
    clock = FakeClock()
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository(
        allocated_millicredits=25000,
        max_millicredits_per_job=3000,
    )
    health_repo = InMemoryBackendHealthRepository()
    artifacts = InMemoryArtifactStore()
    qpu = _PartialCalibrationQpuClient(fail_after=2, use_timeout=True)
    metrics_sink = FakeMetricsSink()

    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        local_simulator=FakeLocalSimulator(),
        qpu_client=qpu,
        clock=clock,
        metrics=metrics_sink,
        max_local_sim_qubits=16,
        health_repo=health_repo,
    )
    unknown = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="cal-partial-1",
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=128,
            max_millicredits_limit=2000,
            anonymized_payload_json=json.dumps({"include_ghz4": False}),
            requested_by="qa",
        )
    )
    assert unknown.status is JobStatus.SUBMIT_UNKNOWN
    meta = json.loads(unknown.metrics_json)
    assert meta["openquantum_job_ids"] == {"bell": "oq-cal-1", "chsh_ab": "oq-cal-2"}
    assert len(meta["expected_circuit_labels"]) == 5

    qpu.remote_jobs[f"kinetix-{unknown.job_id}-bell"] = QpuJobLookup(
        openquantum_job_id="oq-cal-1",
        name=f"kinetix-{unknown.job_id}-bell",
        status="Completed",
        counts={"00": 64, "11": 64},
        calibration_json=None,
    )
    qpu.remote_jobs[f"kinetix-{unknown.job_id}-chsh_ab"] = QpuJobLookup(
        openquantum_job_id="oq-cal-2",
        name=f"kinetix-{unknown.job_id}-chsh_ab",
        status="Completed",
        counts={"00": 64, "11": 64},
        calibration_json=None,
    )

    reconcile_uc = ReconcileUnknownSubmissionsUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        qpu_client=qpu,
        clock=clock,
        metrics=metrics_sink,
        health_repo=health_repo,
    )
    rec = reconcile_uc.execute(max_jobs=10)
    assert rec.reconciled_count == 1
    settled = job_repo.get_by_id(unknown.job_id)
    assert settled is not None
    assert settled.status is JobStatus.FAILED
    assert settled.error_code == "PARTIAL_SUBMIT_INCOMPLETE"
    assert settled.spent_millicredits == 400
    window = budget_repo.get_or_create_active_window(clock.now())
    assert window.millicredits_spent == 400
    assert window.millicredits_reserved == 0


def test_submit_validates_payload_before_persisting_and_preview_quote_compiles_grover() -> None:
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository(
        allocated_millicredits=25000,
        max_millicredits_per_job=3000,
    )
    adapter = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )
    qpu = FakeQpuClient(quoted_millicredits=300)
    clock = FakeClock()

    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=InMemoryArtifactStore(),
        local_simulator=adapter,
        qpu_client=qpu,
        clock=clock,
        metrics=FakeMetricsSink(),
        max_local_sim_qubits=16,
    )
    with pytest.raises(QuantumDomainError):
        submit_uc.execute(
            SubmitQuantumJobCommand(
                idempotency_key="invalid-payload-idem",
                workload_type=WorkloadType.GROVER_PROMO_SEARCH,
                execution_target=ExecutionTarget.LOCAL_SIM,
                backend_class_id="local:qdk",
                shots=64,
                max_millicredits_limit=0,
                anonymized_payload_json='{"num_promos": 1}',
                requested_by="qa",
            )
        )
    assert job_repo.get_by_idempotency_key("invalid-payload-idem") is None

    preview_uc = PreviewQuantumQuoteUseCase(
        budget_repo=budget_repo,
        local_simulator=adapter,
        qpu_client=qpu,
        clock=clock,
    )
    grover_quote = preview_uc.execute(
        PreviewQuantumQuoteCommand(
            workload_type=WorkloadType.GROVER_PROMO_SEARCH,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="aqt:ibex-q1",
            shots=128,
            max_millicredits_limit=1000,
            anonymized_payload_json="{}",
        )
    )
    assert grover_quote.circuits_count == 1
    assert grover_quote.quoted_millicredits == 300
    assert grover_quote.within_budget is True

    cal_quote = preview_uc.execute(
        PreviewQuantumQuoteCommand(
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=128,
            max_millicredits_limit=2000,
            anonymized_payload_json=json.dumps({"include_ghz4": False}),
        )
    )
    assert cal_quote.circuits_count == 5
    assert cal_quote.quoted_millicredits == 1500
    assert cal_quote.within_budget is True

    zero_limit_quote = preview_uc.execute(
        PreviewQuantumQuoteCommand(
            workload_type=WorkloadType.FAIR_TIE_BREAKER,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=128,
            max_millicredits_limit=0,
        )
    )
    assert zero_limit_quote.within_budget is False

    over_cap_quote = preview_uc.execute(
        PreviewQuantumQuoteCommand(
            workload_type=WorkloadType.FAIR_TIE_BREAKER,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=128,
            max_millicredits_limit=9999,
        )
    )
    assert over_cap_quote.within_budget is False


def test_openquantum_adapter_paginates_list_jobs_and_bounds_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_timeouts: List[float] = []

    class _FakeResp:
        def __init__(self, payload: Dict[str, object]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return

        def json(self) -> Dict[str, object]:
            return self._payload

    def _fake_get(url: str, timeout: float = 0.0) -> _FakeResp:
        recorded_timeouts.append(timeout)
        return _FakeResp({"counts": {"00": 50, "11": 50}})

    class _FakeScheduler:
        def __init__(self, auth: object) -> None:
            self._auth = auth

        def list_jobs(
            self,
            limit: int = 50,
            cursor: Optional[str] = None,
        ) -> object:
            if cursor is None:
                return SimpleNamespace(
                    jobs=[
                        SimpleNamespace(
                            id="oq-other",
                            name="other-job",
                            status="Completed",
                            output_data_url=None,
                            calibration_data_url=None,
                        )
                    ],
                    pagination=SimpleNamespace(next_cursor="page-2"),
                )
            return SimpleNamespace(
                jobs=[
                    SimpleNamespace(
                        id="oq-target",
                        name="kinetix-target-job",
                        status="Completed",
                        output_data_url="https://example.invalid/out.json",
                        calibration_data_url=None,
                    )
                ],
                pagination=SimpleNamespace(next_cursor=None),
            )

        def wait_for_job(
            self,
            job_id: str,
            timeout: int = 600,
            interval: float = 5.0,
            verbose: bool = False,
            raise_on_failure: bool = True,
        ) -> object:
            assert raise_on_failure is False
            return SimpleNamespace(
                id=job_id,
                name="failed-job",
                status="Failed",
                output_data_url=None,
                calibration_data_url=None,
            )

        def close(self) -> None:
            return

    monkeypatch.setattr(
        "infrastructure.qpu.openquantum_adapter.SchedulerClient",
        _FakeScheduler,
    )
    monkeypatch.setattr(
        "infrastructure.qpu.openquantum_adapter.requests.get",
        _fake_get,
    )

    adapter = OpenQuantumQpuAdapter("cid", "csec", "phys:oth")
    found = adapter.find_submitted_job_by_name("kinetix-target-job")
    assert found is not None
    assert found.openquantum_job_id == "oq-target"
    assert found.counts == {"00": 50, "11": 50}
    assert len(recorded_timeouts) == 1
    assert recorded_timeouts[0] > 0.0

    failed = adapter.wait_for_completion("oq-failed", timeout_seconds=30)
    assert failed.status == "Failed"
    assert failed.counts is None


def test_http_api_hardening_real_qpu_idempotency_recursion_artifacts_and_500() -> None:
    clock = FakeClock()
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository()
    health_repo = InMemoryBackendHealthRepository()
    artifact_store = InMemoryArtifactStore()
    local_sim = FakeLocalSimulator()
    qpu = FakeQpuClient()
    metrics = PrometheusMetricsSink(service_version="0.2.0-test")

    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifact_store,
        local_simulator=local_sim,
        qpu_client=qpu,
        clock=clock,
        metrics=metrics,
        max_local_sim_qubits=16,
    )

    router = QuantumHttpRouter(
        submit_job=submit_uc,
        get_job=GetQuantumJobUseCase(job_repo),
        list_jobs=ListQuantumJobsUseCase(job_repo),
        get_budget=GetBudgetSummaryUseCase(budget_repo, clock),
        list_health=ListBackendHealthUseCase(health_repo),
        reconcile_unknown=ReconcileUnknownSubmissionsUseCase(
            job_repo=job_repo,
            budget_repo=budget_repo,
            artifact_store=artifact_store,
            qpu_client=qpu,
            clock=clock,
            metrics=metrics,
        ),
        get_artifact=GetQuantumArtifactUseCase(job_repo, artifact_store),
        preview_quote=PreviewQuantumQuoteUseCase(
            budget_repo=budget_repo,
            local_simulator=local_sim,
            qpu_client=qpu,
            clock=clock,
        ),
    )

    missing_idem = router.handle_post(
        "/api/v1/quantum/jobs",
        json.dumps(
            {
                "workloadType": "FAIR_TIE_BREAKER",
                "executionTarget": "REAL_QPU",
                "backendClassId": "iqm:garnet",
                "shots": 64,
                "maxMillicreditsLimit": 1000,
                "confirmQuote": True,
            }
        ).encode("utf-8"),
        {},
    )
    assert missing_idem is not None
    assert int(missing_idem.status) == 400
    assert b"idempotencyKey" in missing_idem.body

    deep_json = (b"{" + b'"a":' * 1500 + b"1" + b"}" * 1500)
    deep_resp = router.handle_post("/api/v1/quantum/jobs", deep_json, {})
    assert deep_resp is not None
    assert int(deep_resp.status) == 400
    assert b"invalid_json" in deep_resp.body

    created_resp = router.handle_post(
        "/api/v1/quantum/jobs",
        json.dumps(
            {
                "idempotencyKey": "local-artifacts-check",
                "workloadType": "FAIR_TIE_BREAKER",
                "executionTarget": "LOCAL_SIM",
                "shots": 64,
                "anonymizedPayload": {"num_candidates": 3},
            }
        ).encode("utf-8"),
        {},
    )
    assert created_resp is not None
    assert int(created_resp.status) == 201
    created_body = json.loads(created_resp.body.decode("utf-8"))
    assert created_body["status"] == "COMPLETED"
    available = created_body["availableArtifacts"]
    assert "circuit.qasm" in available
    assert "circuit.ll" in available
    assert "result.json" in available
    assert "source.qs" not in available
    assert "calibration.json" not in available

    class _CrashRouter(QuantumHttpRouter):
        def handle_get(self, path: str, query: str) -> None:
            raise RuntimeError("Simulated router crash")

    crash_router = _CrashRouter(
        submit_job=submit_uc,
        get_job=GetQuantumJobUseCase(job_repo),
        list_jobs=ListQuantumJobsUseCase(job_repo),
        get_budget=GetBudgetSummaryUseCase(budget_repo, clock),
        list_health=ListBackendHealthUseCase(health_repo),
        reconcile_unknown=ReconcileUnknownSubmissionsUseCase(
            job_repo=job_repo,
            budget_repo=budget_repo,
            artifact_store=artifact_store,
            qpu_client=qpu,
            clock=clock,
            metrics=metrics,
        ),
        get_artifact=GetQuantumArtifactUseCase(job_repo, artifact_store),
        preview_quote=PreviewQuantumQuoteUseCase(
            budget_repo=budget_repo,
            local_simulator=local_sim,
            qpu_client=qpu,
            clock=clock,
        ),
    )
    server = OpsHttpServer(
        host="127.0.0.1",
        port=0,
        service_version="0.2.0-test",
        readiness_check=lambda: True,
        metrics_sink=metrics,
        api_router=crash_router,
    )
    server.start()
    host, port = server.bound_address
    try:
        req = urllib.request.Request(
            f"http://{host}:{port}/api/v1/quantum/budget",
            method="GET",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 500
        body = json.loads(exc_info.value.read().decode("utf-8"))
        assert body["error"] == "internal_error"
    finally:
        server.stop()
