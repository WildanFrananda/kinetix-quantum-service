import json
import uuid
from dataclasses import dataclass
from typing import Dict, Optional

from application.ports.artifact_store import ArtifactStorePort
from application.ports.backend_health_repository import BackendHealthRepositoryPort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.clock import ClockPort
from application.ports.frozen_angle_repository import FrozenAngleRepositoryPort
from application.ports.job_repository import JobRepositoryPort
from application.ports.local_simulator import LocalSimulatorPort
from application.ports.metrics_sink import MetricsSinkPort
from application.ports.qaoa_optimizer import QaoaOptimizerPort
from application.ports.qpu_client import QpuClientPort
from application.run_calibration_probe_use_case import (
    CalibrationProbeOptions,
    RunCalibrationProbeUseCase,
)
from application.run_fair_tie_breaker_use_case import (
    FairTieBreakerOptions,
    RunFairTieBreakerUseCase,
)
from application.run_grover_promo_search_use_case import RunGroverPromoSearchUseCase
from application.run_matching_dispatch_qaoa_use_case import (
    RunMatchingDispatchQaoaUseCase,
)
from application.run_warehouse_wave_qaoa_use_case import RunWarehouseWaveQaoaUseCase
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
from domain.fair_tie_breaker import FairTieBreakerEvaluator
from domain.grover_promo_search import PromoStackProblem
from domain.matching_dispatch import MatchingDispatchProblem
from domain.quantum_job import QuantumJob
from domain.warehouse_wave import WarehouseWaveProblem

_WORKLOAD_ENTRYPOINTS: Dict[WorkloadType, str] = {
    WorkloadType.CALIBRATION_PROBE: "Kinetix.Quantum.Workloads.BellProbe()",
    WorkloadType.FAIR_TIE_BREAKER: "Kinetix.Quantum.Workloads.SampleUniformBits(2)",
    WorkloadType.GROVER_PROMO_SEARCH: "Kinetix.Quantum.Workloads.BellProbe()",
    WorkloadType.WAREHOUSE_WAVE_QAOA: "Kinetix.Quantum.Workloads.BellProbe()",
    WorkloadType.MATCHING_DISPATCH_QAOA: "Kinetix.Quantum.Workloads.BellProbe()",
}


@dataclass(frozen=True)
class SubmitQuantumJobCommand:
    idempotency_key: str
    workload_type: WorkloadType
    execution_target: ExecutionTarget
    backend_class_id: str
    shots: int
    max_millicredits_limit: int
    anonymized_payload_json: str
    requested_by: str


class SubmitQuantumJobUseCase:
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
        health_repo: Optional[BackendHealthRepositoryPort] = None,
        frozen_angle_repo: Optional[FrozenAngleRepositoryPort] = None,
        qaoa_optimizer: Optional[QaoaOptimizerPort] = None,
    ) -> None:
        self._job_repo = job_repo
        self._budget_repo = budget_repo
        self._artifact_store = artifact_store
        self._local_simulator = local_simulator
        self._qpu_client = qpu_client
        self._clock = clock
        self._metrics = metrics
        self._max_local_sim_qubits = max_local_sim_qubits
        self._calibration_probe: Optional[RunCalibrationProbeUseCase] = (
            RunCalibrationProbeUseCase(
                job_repo=job_repo,
                budget_repo=budget_repo,
                health_repo=health_repo,
                artifact_store=artifact_store,
                local_simulator=local_simulator,
                qpu_client=qpu_client,
                clock=clock,
                metrics=metrics,
                max_local_sim_qubits=max_local_sim_qubits,
            )
            if health_repo is not None
            else None
        )
        self._fair_tie_breaker = RunFairTieBreakerUseCase(
            job_repo=job_repo,
            budget_repo=budget_repo,
            artifact_store=artifact_store,
            local_simulator=local_simulator,
            qpu_client=qpu_client,
            clock=clock,
            metrics=metrics,
            max_local_sim_qubits=max_local_sim_qubits,
        )
        self._grover_promo_search = RunGroverPromoSearchUseCase(
            job_repo=job_repo,
            budget_repo=budget_repo,
            artifact_store=artifact_store,
            local_simulator=local_simulator,
            qpu_client=qpu_client,
            clock=clock,
            metrics=metrics,
            max_local_sim_qubits=max_local_sim_qubits,
        )
        self._warehouse_wave_qaoa: Optional[RunWarehouseWaveQaoaUseCase] = (
            RunWarehouseWaveQaoaUseCase(
                job_repo=job_repo,
                budget_repo=budget_repo,
                frozen_angle_repo=frozen_angle_repo,
                artifact_store=artifact_store,
                local_simulator=local_simulator,
                qaoa_optimizer=qaoa_optimizer,
                qpu_client=qpu_client,
                clock=clock,
                metrics=metrics,
                max_local_sim_qubits=max_local_sim_qubits,
            )
            if frozen_angle_repo is not None and qaoa_optimizer is not None
            else None
        )
        self._matching_dispatch_qaoa: Optional[RunMatchingDispatchQaoaUseCase] = (
            RunMatchingDispatchQaoaUseCase(
                job_repo=job_repo,
                budget_repo=budget_repo,
                frozen_angle_repo=frozen_angle_repo,
                artifact_store=artifact_store,
                local_simulator=local_simulator,
                qaoa_optimizer=qaoa_optimizer,
                qpu_client=qpu_client,
                clock=clock,
                metrics=metrics,
                max_local_sim_qubits=max_local_sim_qubits,
            )
            if frozen_angle_repo is not None and qaoa_optimizer is not None
            else None
        )

    def execute(self, command: SubmitQuantumJobCommand) -> QuantumJob:
        existing = self._job_repo.get_by_idempotency_key(command.idempotency_key)
        if existing is not None:
            return existing

        if command.shots <= 0:
            raise ValueError("shots must be positive")

        payload_json = command.anonymized_payload_json or "{}"
        validated_qubits = self._validate_payload_and_resolve_qubits(
            workload_type=command.workload_type,
            payload_json=payload_json,
        )

        now = self._clock.now()
        job_id = str(uuid.uuid4())
        entrypoint = _WORKLOAD_ENTRYPOINTS[command.workload_type]
        bundle = self._local_simulator.compile_entrypoint(
            entrypoint=entrypoint,
            version=OpenQasmVersion.V2_0,
        )
        resolved_qubits = (
            validated_qubits
            if self._has_specialized_handler(command.workload_type)
            else bundle.num_qubits
        )

        artifact_prefix = f"jobs/{job_id}"
        backend_id = (
            "local:qdk"
            if command.execution_target is ExecutionTarget.LOCAL_SIM
            else command.backend_class_id
        )

        job = QuantumJob(
            job_id=job_id,
            idempotency_key=command.idempotency_key,
            workload_type=command.workload_type,
            execution_target=command.execution_target,
            backend_class_id=backend_id,
            shots=command.shots,
            num_qubits=resolved_qubits,
            status=JobStatus.PENDING,
            outcome=JobOutcome.UNSPECIFIED,
            max_millicredits_limit=command.max_millicredits_limit,
            quoted_millicredits=0,
            spent_millicredits=0,
            openquantum_job_id=None,
            qs_sha256=bundle.qs_sha256,
            artifact_prefix=artifact_prefix,
            anonymized_payload_json=payload_json,
            metrics_json="{}",
            error_code="",
            error_message="",
            requested_by=command.requested_by,
            created_at=now,
            updated_at=now,
        )
        self._job_repo.save(job)

        if (
            command.workload_type is WorkloadType.CALIBRATION_PROBE
            and self._calibration_probe is not None
        ):
            return self._calibration_probe.execute_for_job(job)

        if command.workload_type is WorkloadType.FAIR_TIE_BREAKER:
            return self._fair_tie_breaker.execute_for_job(job)

        if command.workload_type is WorkloadType.GROVER_PROMO_SEARCH:
            return self._grover_promo_search.execute_for_job(job)

        if (
            command.workload_type is WorkloadType.WAREHOUSE_WAVE_QAOA
            and self._warehouse_wave_qaoa is not None
        ):
            return self._warehouse_wave_qaoa.execute_for_job(job)

        if (
            command.workload_type is WorkloadType.MATCHING_DISPATCH_QAOA
            and self._matching_dispatch_qaoa is not None
        ):
            return self._matching_dispatch_qaoa.execute_for_job(job)

        if command.execution_target is ExecutionTarget.LOCAL_SIM:
            return self._execute_local(job, entrypoint, bundle.qir_ll, bundle.qasm)

        return self._execute_real_qpu(job, bundle.qir_ll, bundle.qasm)

    def _has_specialized_handler(self, workload_type: WorkloadType) -> bool:
        if workload_type is WorkloadType.CALIBRATION_PROBE:
            return self._calibration_probe is not None
        if workload_type in (
            WorkloadType.FAIR_TIE_BREAKER,
            WorkloadType.GROVER_PROMO_SEARCH,
        ):
            return True
        if workload_type is WorkloadType.WAREHOUSE_WAVE_QAOA:
            return self._warehouse_wave_qaoa is not None
        if workload_type is WorkloadType.MATCHING_DISPATCH_QAOA:
            return self._matching_dispatch_qaoa is not None
        return False

    def _validate_payload_and_resolve_qubits(
        self,
        workload_type: WorkloadType,
        payload_json: str,
    ) -> int:
        if workload_type is WorkloadType.CALIBRATION_PROBE:
            options = CalibrationProbeOptions.from_payload_json(payload_json)
            return 4 if options.include_ghz4 else 2
        if workload_type is WorkloadType.FAIR_TIE_BREAKER:
            tie_options = FairTieBreakerOptions.from_payload_json(payload_json)
            return FairTieBreakerEvaluator().required_bits(
                tie_options.num_candidates,
                max_qubits=self._max_local_sim_qubits,
            )
        if workload_type is WorkloadType.GROVER_PROMO_SEARCH:
            return PromoStackProblem.from_payload_json(
                payload_json
            ).total_qubits_required
        if workload_type is WorkloadType.WAREHOUSE_WAVE_QAOA:
            return len(WarehouseWaveProblem.from_payload_json(payload_json).tasks)
        return MatchingDispatchProblem.from_payload_json(payload_json).num_qubits

    def _execute_local(
        self,
        job: QuantumJob,
        entrypoint: str,
        qir_ll: str,
        qasm: str,
    ) -> QuantumJob:
        try:
            QuantumJob.validate_local_sim_qubits(
                job.num_qubits,
                self._max_local_sim_qubits,
            )
        except QubitLimitExceededError as exc:
            failed = job.transition(
                next_status=JobStatus.FAILED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.FAILED,
                error_code="LOCAL_SIM_QUBIT_LIMIT_EXCEEDED",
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

        sim_result = self._local_simulator.simulate_entrypoint(
            entrypoint=entrypoint,
            shots=job.shots,
        )
        self._metrics.record_local_sim_duration(
            job.workload_type,
            sim_result.duration_seconds,
        )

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
        metrics_payload = json.dumps(
            {
                "counts": sim_result.counts,
                "duration_seconds": sim_result.duration_seconds,
                "execution_mode": "LOCAL_SIM",
            }
        )
        self._artifact_store.put_text(
            f"{job.artifact_prefix}/result.json",
            metrics_payload,
            "application/json",
        )

        completed = job.transition(
            next_status=JobStatus.COMPLETED,
            updated_at=self._clock.now(),
            outcome=JobOutcome.COMPLETED,
            metrics_json=metrics_payload,
        )
        self._job_repo.save(completed)
        self._metrics.record_job_outcome(
            completed.workload_type,
            completed.execution_target,
            completed.backend_class_id,
            completed.outcome,
        )
        return completed

    def _execute_real_qpu(
        self,
        job: QuantumJob,
        qir_ll: str,
        qasm: str,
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

        qpu_job_name = f"kinetix-{job.job_id}"
        try:
            quote = self._qpu_client.prepare_and_quote(
                job_name=qpu_job_name,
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
            )
            self._job_repo.save(quoted_job)
            committed_window = self._budget_repo.commit_millicredits(
                window_id=window.window_id,
                reserved_millicredits=job.max_millicredits_limit,
                actual_spent_millicredits=quote.quoted_millicredits,
                now=self._clock.now(),
            )
            self._metrics.record_budget_window(committed_window)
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
        return submitted
