import json
from typing import Dict, Optional

from application.ports.artifact_store import ArtifactStorePort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.clock import ClockPort
from application.ports.job_repository import JobRepositoryPort
from application.ports.local_simulator import LocalSimulatorPort
from application.ports.metrics_sink import MetricsSinkPort
from application.ports.qpu_client import QpuClientPort
from domain.enums import (
    ExecutionTarget,
    JobOutcome,
    JobStatus,
    OpenQasmVersion,
    WorkloadType,
)
from domain.errors import (
    BudgetLimitExceededError,
    QpuUnavailableError,
    QubitLimitExceededError,
    SubmitUnknownError,
)
from domain.grover_promo_search import (
    ClassicalPromoBaseline,
    FaultTolerantResourceEstimate,
    GroverPromoEvaluator,
    PromoStackProblem,
)
from domain.quantum_job import QuantumJob

_MAX_CLASSICAL_BASELINE_PROMOS = 20
_TERMINAL_FAILURE_STATUSES = frozenset({"failed", "canceled", "cancelled"})


class RunGroverPromoSearchUseCase:
    def __init__(
        self,
        job_repo: JobRepositoryPort,
        budget_repo: BudgetLedgerRepositoryPort,
        artifact_store: ArtifactStorePort,
        local_simulator: LocalSimulatorPort,
        qpu_client: QpuClientPort,
        clock: ClockPort,
        metrics: MetricsSinkPort,
        max_local_sim_qubits: int,
    ) -> None:
        self._job_repo = job_repo
        self._budget_repo = budget_repo
        self._artifact_store = artifact_store
        self._local_simulator = local_simulator
        self._qpu_client = qpu_client
        self._clock = clock
        self._metrics = metrics
        self._max_local_sim_qubits = max_local_sim_qubits
        self._evaluator = GroverPromoEvaluator()

    def execute_for_job(self, job: QuantumJob) -> QuantumJob:
        problem = PromoStackProblem.from_payload_json(job.anonymized_payload_json)
        if job.execution_target is ExecutionTarget.LOCAL_SIM:
            try:
                QuantumJob.validate_local_sim_qubits(
                    problem.total_qubits_required,
                    self._max_local_sim_qubits,
                )
            except QubitLimitExceededError as exc:
                return self._fail_qubit_limit(
                    job,
                    "LOCAL_SIM_QUBIT_LIMIT_EXCEEDED",
                    str(exc),
                )

        if problem.num_promos > _MAX_CLASSICAL_BASELINE_PROMOS:
            return self._fail_qubit_limit(
                job,
                "QUBIT_LIMIT_EXCEEDED",
                (
                    f"num_promos {problem.num_promos} exceeds classical baseline cap "
                    f"{_MAX_CLASSICAL_BASELINE_PROMOS}"
                ),
            )

        baseline = self._evaluator.solve_classical_baseline(problem)
        iterations = (
            problem.iterations
            if problem.iterations is not None
            else baseline.optimal_iterations
        )
        entrypoint = self._evaluator.build_qsharp_entrypoint(problem, iterations)

        if job.execution_target is ExecutionTarget.LOCAL_SIM:
            return self._run_local(job, problem, baseline, iterations, entrypoint)

        return self._run_real_qpu(job, problem, baseline, iterations, entrypoint)

    def _fail_qubit_limit(
        self,
        job: QuantumJob,
        error_code: str,
        message: str,
    ) -> QuantumJob:
        failed = job.transition(
            next_status=JobStatus.FAILED,
            updated_at=self._clock.now(),
            outcome=JobOutcome.FAILED,
            error_code=error_code,
            error_message=message,
        )
        self._job_repo.save(failed)
        self._metrics.record_job_outcome(
            failed.workload_type,
            failed.execution_target,
            failed.backend_class_id,
            failed.outcome,
        )
        return failed

    def _run_local(
        self,
        job: QuantumJob,
        problem: PromoStackProblem,
        baseline: ClassicalPromoBaseline,
        iterations: int,
        entrypoint: str,
    ) -> QuantumJob:
        sim = self._local_simulator.simulate_entrypoint(
            entrypoint=entrypoint,
            shots=job.shots,
        )
        self._metrics.record_local_sim_duration(
            WorkloadType.GROVER_PROMO_SEARCH,
            sim.duration_seconds,
        )

        resource_estimate: Optional[FaultTolerantResourceEstimate] = None
        if problem.include_resource_estimate:
            resource_estimate = self._local_simulator.estimate_resources(entrypoint)

        grover_metrics = self._evaluator.evaluate(
            problem=problem,
            baseline=baseline,
            iterations=iterations,
            counts=sim.counts,
            resource_estimate=resource_estimate,
        )

        if problem.total_qubits_required <= 4:
            bundle = self._local_simulator.compile_entrypoint(
                entrypoint=entrypoint,
                version=OpenQasmVersion.V2_0,
            )
            self._artifact_store.put_text(
                f"{job.artifact_prefix}/circuit.ll",
                bundle.qir_ll,
                "text/plain",
            )
            self._artifact_store.put_text(
                f"{job.artifact_prefix}/circuit.qasm",
                bundle.qasm,
                "text/plain",
            )

        payload: Dict[str, object] = {
            **grover_metrics.to_dict(),
            "execution_mode": "LOCAL_SIM",
            "duration_seconds": sim.duration_seconds,
        }
        metrics_json = json.dumps(payload)
        self._artifact_store.put_text(
            f"{job.artifact_prefix}/result.json",
            metrics_json,
            "application/json",
        )

        completed = job.transition(
            next_status=JobStatus.COMPLETED,
            updated_at=self._clock.now(),
            outcome=JobOutcome.COMPLETED,
            metrics_json=metrics_json,
        )
        self._job_repo.save(completed)
        self._metrics.record_job_outcome(
            completed.workload_type,
            completed.execution_target,
            completed.backend_class_id,
            completed.outcome,
        )
        return completed

    def _run_real_qpu(
        self,
        job: QuantumJob,
        problem: PromoStackProblem,
        baseline: ClassicalPromoBaseline,
        iterations: int,
        entrypoint: str,
    ) -> QuantumJob:
        bundle = self._local_simulator.compile_entrypoint(
            entrypoint=entrypoint,
            version=OpenQasmVersion.V2_0,
        )
        now = self._clock.now()
        window = self._budget_repo.get_or_create_active_window(now)
        try:
            reserved = self._budget_repo.reserve_millicredits(
                window_id=window.window_id,
                millicredits=job.max_millicredits_limit,
                now=now,
            )
            self._metrics.record_budget_window(reserved)
        except BudgetLimitExceededError as exc:
            exceeded = job.transition(
                next_status=JobStatus.BUDGET_EXCEEDED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.BUDGET_EXCEEDED,
                error_code="BUDGET_EXCEEDED",
                error_message=str(exc),
            )
            self._job_repo.save(exceeded)
            self._metrics.record_job_outcome(
                exceeded.workload_type,
                exceeded.execution_target,
                exceeded.backend_class_id,
                exceeded.outcome,
            )
            return exceeded

        try:
            quote = self._qpu_client.prepare_and_quote(
                job_name=f"kinetix-{job.job_id}",
                backend_class_id=job.backend_class_id,
                qasm=bundle.qasm,
                shots=job.shots,
            )
        except QpuUnavailableError as exc:
            released = self._budget_repo.release_millicredits(
                window_id=window.window_id,
                reserved_millicredits=job.max_millicredits_limit,
                now=self._clock.now(),
            )
            self._metrics.record_budget_window(released)
            unavailable = job.transition(
                next_status=JobStatus.FAILED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.QPU_UNAVAILABLE,
                error_code="QPU_UNAVAILABLE",
                error_message=str(exc),
            )
            self._job_repo.save(unavailable)
            self._metrics.record_job_outcome(
                unavailable.workload_type,
                unavailable.execution_target,
                unavailable.backend_class_id,
                unavailable.outcome,
            )
            return unavailable

        if quote.quoted_millicredits > job.max_millicredits_limit:
            released = self._budget_repo.release_millicredits(
                window_id=window.window_id,
                reserved_millicredits=job.max_millicredits_limit,
                now=self._clock.now(),
            )
            self._metrics.record_budget_window(released)
            exceeded = job.transition(
                next_status=JobStatus.BUDGET_EXCEEDED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.BUDGET_EXCEEDED,
                quoted_millicredits=quote.quoted_millicredits,
                error_code="BUDGET_EXCEEDED",
                error_message=(
                    f"Quoted {quote.quoted_millicredits} millicredits exceeds limit "
                    f"{job.max_millicredits_limit}"
                ),
            )
            self._job_repo.save(exceeded)
            self._metrics.record_job_outcome(
                exceeded.workload_type,
                exceeded.execution_target,
                exceeded.backend_class_id,
                exceeded.outcome,
            )
            return exceeded

        try:
            self._artifact_store.put_text(
                f"{job.artifact_prefix}/circuit.ll",
                bundle.qir_ll,
                "text/plain",
            )
            self._artifact_store.put_text(
                f"{job.artifact_prefix}/circuit.qasm",
                bundle.qasm,
                "text/plain",
            )
            quoted_job = job.transition(
                next_status=JobStatus.QUOTED,
                updated_at=self._clock.now(),
                quoted_millicredits=quote.quoted_millicredits,
                qs_sha256=bundle.qs_sha256,
            )
            self._job_repo.save(quoted_job)
            committed = self._budget_repo.commit_millicredits(
                window_id=window.window_id,
                reserved_millicredits=job.max_millicredits_limit,
                actual_spent_millicredits=quote.quoted_millicredits,
                now=self._clock.now(),
            )
            self._metrics.record_budget_window(committed)
        except Exception as exc:
            released = self._budget_repo.release_millicredits(
                window_id=window.window_id,
                reserved_millicredits=job.max_millicredits_limit,
                now=self._clock.now(),
            )
            self._metrics.record_budget_window(released)
            failed = job.transition(
                next_status=JobStatus.FAILED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.FAILED,
                error_code="PRE_SUBMISSION_ERROR",
                error_message=str(exc),
            )
            self._job_repo.save(failed)
            self._metrics.record_job_outcome(
                failed.workload_type,
                failed.execution_target,
                failed.backend_class_id,
                failed.outcome,
            )
            return failed

        try:
            receipt = self._qpu_client.submit_prepared(quote)
        except SubmitUnknownError as exc:
            unknown = quoted_job.transition(
                next_status=JobStatus.SUBMIT_UNKNOWN,
                updated_at=self._clock.now(),
                outcome=JobOutcome.SUBMIT_UNKNOWN,
                spent_millicredits=quote.quoted_millicredits,
                error_code="SUBMIT_UNKNOWN",
                error_message=str(exc),
            )
            self._job_repo.save(unknown)
            self._metrics.record_job_outcome(
                unknown.workload_type,
                unknown.execution_target,
                unknown.backend_class_id,
                unknown.outcome,
            )
            return unknown
        except QpuUnavailableError as exc:
            refunded = self._budget_repo.refund_millicredits(
                window_id=window.window_id,
                spent_millicredits=quote.quoted_millicredits,
                now=self._clock.now(),
            )
            self._metrics.record_budget_window(refunded)
            unavailable = quoted_job.transition(
                next_status=JobStatus.FAILED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.QPU_UNAVAILABLE,
                spent_millicredits=0,
                error_code="QPU_UNAVAILABLE",
                error_message=str(exc),
            )
            self._job_repo.save(unavailable)
            self._metrics.record_job_outcome(
                unavailable.workload_type,
                unavailable.execution_target,
                unavailable.backend_class_id,
                unavailable.outcome,
            )
            return unavailable

        submitted = quoted_job.transition(
            next_status=JobStatus.SUBMITTED,
            updated_at=self._clock.now(),
            spent_millicredits=quote.quoted_millicredits,
            openquantum_job_id=receipt.openquantum_job_id,
            metrics_json=json.dumps(
                {
                    "iterations": iterations,
                    "openquantum_job_id": receipt.openquantum_job_id,
                }
            ),
        )
        self._job_repo.save(submitted)

        if not problem.wait_for_qpu_result:
            return submitted

        try:
            lookup = self._qpu_client.wait_for_completion(receipt.openquantum_job_id)
        except QpuUnavailableError as exc:
            deferred = submitted.transition(
                next_status=JobStatus.RUNNING_ON_QPU,
                updated_at=self._clock.now(),
                outcome=JobOutcome.UNSPECIFIED,
                error_code="QPU_POLL_DEFERRED",
                error_message=str(exc),
            )
            self._job_repo.save(deferred)
            return deferred

        if lookup.status.lower() in _TERMINAL_FAILURE_STATUSES:
            failed = submitted.transition(
                next_status=JobStatus.FAILED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.FAILED,
                error_code="QPU_JOB_FAILED",
                error_message=f"Remote QPU Grover job ended with status {lookup.status}",
            )
            self._job_repo.save(failed)
            self._metrics.record_job_outcome(
                failed.workload_type,
                failed.execution_target,
                failed.backend_class_id,
                failed.outcome,
            )
            return failed

        if lookup.counts is None or sum(lookup.counts.values()) <= 0:
            failed = submitted.transition(
                next_status=JobStatus.FAILED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.QPU_UNAVAILABLE,
                error_code="QPU_RESULT_UNAVAILABLE",
                error_message="Completed QPU Grover job returned empty shot counts",
            )
            self._job_repo.save(failed)
            self._metrics.record_job_outcome(
                failed.workload_type,
                failed.execution_target,
                failed.backend_class_id,
                failed.outcome,
            )
            return failed

        resource_estimate: Optional[FaultTolerantResourceEstimate] = None
        if problem.include_resource_estimate:
            resource_estimate = self._local_simulator.estimate_resources(entrypoint)

        grover_metrics = self._evaluator.evaluate(
            problem=problem,
            baseline=baseline,
            iterations=iterations,
            counts=lookup.counts,
            resource_estimate=resource_estimate,
        )
        if lookup.calibration_json is not None:
            self._artifact_store.put_text(
                f"{job.artifact_prefix}/calibration.json",
                lookup.calibration_json,
                "application/json",
            )
        payload: Dict[str, object] = {
            **grover_metrics.to_dict(),
            "execution_mode": "REAL_QPU",
            "openquantum_job_id": receipt.openquantum_job_id,
        }
        metrics_json = json.dumps(payload)
        self._artifact_store.put_text(
            f"{job.artifact_prefix}/result.json",
            metrics_json,
            "application/json",
        )
        completed = submitted.transition(
            next_status=JobStatus.COMPLETED,
            updated_at=self._clock.now(),
            outcome=JobOutcome.COMPLETED,
            metrics_json=metrics_json,
        )
        self._job_repo.save(completed)
        self._metrics.record_job_outcome(
            completed.workload_type,
            completed.execution_target,
            completed.backend_class_id,
            completed.outcome,
        )
        return completed
