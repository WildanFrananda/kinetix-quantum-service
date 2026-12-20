import json
from dataclasses import dataclass
from typing import Dict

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
    QuantumDomainError,
    SubmitUnknownError,
)
from domain.fair_tie_breaker import FairTieBreakerEvaluator
from domain.quantum_job import QuantumJob

_TERMINAL_FAILURE_STATUSES = frozenset({"failed", "canceled", "cancelled"})


@dataclass(frozen=True)
class FairTieBreakerOptions:
    num_candidates: int
    wait_for_qpu_result: bool = True

    @classmethod
    def from_payload_json(cls, payload_json: str) -> "FairTieBreakerOptions":
        if not payload_json.strip():
            return cls(num_candidates=2)
        try:
            parsed = json.loads(payload_json)
        except json.JSONDecodeError as exc:
            raise QuantumDomainError(
                f"Invalid FairTieBreaker payload JSON: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise QuantumDomainError("FairTieBreaker payload must be a JSON object")
        raw_candidates = parsed.get("num_candidates", 2)
        if isinstance(raw_candidates, bool) or not isinstance(raw_candidates, int):
            raise QuantumDomainError("num_candidates must be an integer")
        return cls(
            num_candidates=raw_candidates,
            wait_for_qpu_result=bool(parsed.get("wait_for_qpu_result", True)),
        )


class RunFairTieBreakerUseCase:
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
        self._evaluator = FairTieBreakerEvaluator()

    def execute_for_job(self, job: QuantumJob) -> QuantumJob:
        options = FairTieBreakerOptions.from_payload_json(job.anonymized_payload_json)
        num_bits = self._evaluator.required_bits(
            options.num_candidates,
            max_qubits=self._max_local_sim_qubits,
        )
        entrypoint = f"Kinetix.Quantum.Workloads.SampleUniformBits({num_bits})"
        bundle = self._local_simulator.compile_entrypoint(
            entrypoint=entrypoint,
            version=OpenQasmVersion.V2_0,
        )

        if job.execution_target is ExecutionTarget.LOCAL_SIM:
            QuantumJob.validate_local_sim_qubits(
                bundle.num_qubits,
                self._max_local_sim_qubits,
            )
            sim = self._local_simulator.simulate_entrypoint(
                entrypoint=entrypoint,
                shots=job.shots,
            )
            self._metrics.record_local_sim_duration(
                WorkloadType.FAIR_TIE_BREAKER,
                sim.duration_seconds,
            )
            try:
                tie_metrics = self._evaluator.evaluate_shots(
                    num_candidates=options.num_candidates,
                    shot_bitstrings=sim.raw_bitstrings,
                )
            except QuantumDomainError as exc:
                failed = job.transition(
                    next_status=JobStatus.FAILED,
                    updated_at=self._clock.now(),
                    outcome=JobOutcome.FAILED,
                    qs_sha256=bundle.qs_sha256,
                    error_code="REJECTION_EXHAUSTED",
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
                **tie_metrics.to_dict(),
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
                qs_sha256=bundle.qs_sha256,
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

        return self._run_real_qpu(
            job=job,
            num_candidates=options.num_candidates,
            wait_for_qpu_result=options.wait_for_qpu_result,
            qir_ll=bundle.qir_ll,
            qasm=bundle.qasm,
            qs_sha256=bundle.qs_sha256,
        )

    def _run_real_qpu(
        self,
        job: QuantumJob,
        num_candidates: int,
        wait_for_qpu_result: bool,
        qir_ll: str,
        qasm: str,
        qs_sha256: str,
    ) -> QuantumJob:
        now = self._clock.now()
        window = self._budget_repo.get_or_create_active_window(now)
        try:
            reserved_window = self._budget_repo.reserve_millicredits(
                window_id=window.window_id,
                millicredits=job.max_millicredits_limit,
                now=now,
            )
            self._metrics.record_budget_window(reserved_window)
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
                qasm=qasm,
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
                qir_ll,
                "text/plain",
            )
            self._artifact_store.put_text(
                f"{job.artifact_prefix}/circuit.qasm",
                qasm,
                "text/plain",
            )
            quoted_job = job.transition(
                next_status=JobStatus.QUOTED,
                updated_at=self._clock.now(),
                quoted_millicredits=quote.quoted_millicredits,
                qs_sha256=qs_sha256,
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
        )
        self._job_repo.save(submitted)

        if not wait_for_qpu_result:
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
                error_message=f"Remote QPU tie-breaker ended with status {lookup.status}",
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
                error_message="Completed QPU tie-breaker returned empty shot counts",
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
            tie_metrics = self._evaluator.evaluate_from_counts(
                num_candidates=num_candidates,
                counts=lookup.counts,
                audit_seed_id=receipt.openquantum_job_id,
            )
        except QuantumDomainError as exc:
            failed = submitted.transition(
                next_status=JobStatus.FAILED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.FAILED,
                error_code="REJECTION_EXHAUSTED",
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

        if lookup.calibration_json is not None:
            self._artifact_store.put_text(
                f"{job.artifact_prefix}/calibration.json",
                lookup.calibration_json,
                "application/json",
            )
        payload: Dict[str, object] = {
            **tie_metrics.to_dict(),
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
