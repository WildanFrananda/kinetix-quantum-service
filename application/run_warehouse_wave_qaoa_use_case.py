import json
import uuid
from typing import Dict, Tuple

from application.ports.artifact_store import ArtifactStorePort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.clock import ClockPort
from application.ports.frozen_angle_repository import FrozenAngleRepositoryPort
from application.ports.job_repository import JobRepositoryPort
from application.ports.local_simulator import LocalSimulatorPort
from application.ports.metrics_sink import MetricsSinkPort
from application.ports.qaoa_optimizer import QaoaOptimizerPort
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
from domain.frozen_angles import FrozenQaoaAngles
from domain.ising_model import ExactIsingSolution, IsingHamiltonian
from domain.quantum_job import QuantumJob
from domain.warehouse_wave import WarehouseWaveEvaluator, WarehouseWaveProblem

_MAX_EXACT_SOLVER_QUBITS = 20
_TERMINAL_FAILURE_STATUSES = frozenset({"failed", "canceled", "cancelled"})


class RunWarehouseWaveQaoaUseCase:
    def __init__(
        self,
        job_repo: JobRepositoryPort,
        budget_repo: BudgetLedgerRepositoryPort,
        frozen_angle_repo: FrozenAngleRepositoryPort,
        artifact_store: ArtifactStorePort,
        local_simulator: LocalSimulatorPort,
        qaoa_optimizer: QaoaOptimizerPort,
        qpu_client: QpuClientPort,
        clock: ClockPort,
        metrics: MetricsSinkPort,
        max_local_sim_qubits: int,
    ) -> None:
        self._job_repo = job_repo
        self._budget_repo = budget_repo
        self._frozen_angle_repo = frozen_angle_repo
        self._artifact_store = artifact_store
        self._local_simulator = local_simulator
        self._qaoa_optimizer = qaoa_optimizer
        self._qpu_client = qpu_client
        self._clock = clock
        self._metrics = metrics
        self._max_local_sim_qubits = max_local_sim_qubits
        self._evaluator = WarehouseWaveEvaluator()

    def execute_for_job(self, job: QuantumJob) -> QuantumJob:
        problem = WarehouseWaveProblem.from_payload_json(job.anonymized_payload_json)
        hamiltonian = problem.to_ising_hamiltonian()

        cached = (
            self._frozen_angle_repo.get_latest(problem.workload_key, problem.depth_p)
            if problem.reuse_frozen_angles
            else None
        )
        requires_local_sim = (
            job.execution_target is ExecutionTarget.LOCAL_SIM or cached is None
        )
        if requires_local_sim:
            try:
                QuantumJob.validate_local_sim_qubits(
                    hamiltonian.num_qubits,
                    self._max_local_sim_qubits,
                )
            except QubitLimitExceededError as exc:
                return self._fail_qubit_limit(
                    job,
                    "LOCAL_SIM_QUBIT_LIMIT_EXCEEDED",
                    str(exc),
                )

        if hamiltonian.num_qubits > _MAX_EXACT_SOLVER_QUBITS:
            return self._fail_qubit_limit(
                job,
                "QUBIT_LIMIT_EXCEEDED",
                (
                    f"Warehouse QAOA problem requires {hamiltonian.num_qubits} qubits "
                    f"which exceeds exact baseline cap {_MAX_EXACT_SOLVER_QUBITS}"
                ),
            )

        exact = self._evaluator.solve_exact(hamiltonian)

        reused_frozen = False
        gammas: Tuple[float, ...]
        betas: Tuple[float, ...]
        optimizer_evals = 0
        optimizer_seconds = 0.0

        active_job = job
        if cached is not None:
            reused_frozen = True
            gammas = cached.gammas
            betas = cached.betas
        else:
            active_job = job.transition(
                next_status=JobStatus.OPTIMIZING_LOCAL,
                updated_at=self._clock.now(),
            )
            self._job_repo.save(active_job)
            warm_start = self._qaoa_optimizer.optimize(hamiltonian, problem.depth_p)
            gammas = warm_start.gammas
            betas = warm_start.betas
            optimizer_evals = warm_start.optimizer_evaluations
            optimizer_seconds = warm_start.duration_seconds

        entrypoint = hamiltonian.build_qsharp_entrypoint(gammas, betas)
        if active_job.execution_target is ExecutionTarget.LOCAL_SIM:
            return self._run_local(
                job=active_job,
                problem=problem,
                hamiltonian=hamiltonian,
                exact=exact,
                gammas=gammas,
                betas=betas,
                reused_frozen=reused_frozen,
                optimizer_evals=optimizer_evals,
                optimizer_seconds=optimizer_seconds,
                entrypoint=entrypoint,
            )

        return self._run_real_qpu(
            job=active_job,
            problem=problem,
            hamiltonian=hamiltonian,
            exact=exact,
            gammas=gammas,
            betas=betas,
            reused_frozen=reused_frozen,
            optimizer_evals=optimizer_evals,
            optimizer_seconds=optimizer_seconds,
            entrypoint=entrypoint,
        )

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
        problem: WarehouseWaveProblem,
        hamiltonian: IsingHamiltonian,
        exact: ExactIsingSolution,
        gammas: Tuple[float, ...],
        betas: Tuple[float, ...],
        reused_frozen: bool,
        optimizer_evals: int,
        optimizer_seconds: float,
        entrypoint: str,
    ) -> QuantumJob:
        bundle = self._local_simulator.compile_entrypoint(
            entrypoint=entrypoint,
            version=OpenQasmVersion.V2_0,
        )
        sim = self._local_simulator.simulate_entrypoint(
            entrypoint=entrypoint,
            shots=job.shots,
        )
        self._metrics.record_local_sim_duration(
            WorkloadType.WAREHOUSE_WAVE_QAOA,
            sim.duration_seconds,
        )

        wave_metrics = self._evaluator.evaluate(
            problem=problem,
            hamiltonian=hamiltonian,
            exact=exact,
            counts=sim.counts,
            gammas=gammas,
            betas=betas,
            reused_frozen_angles=reused_frozen,
        )

        if not reused_frozen:
            self._frozen_angle_repo.save(
                FrozenQaoaAngles(
                    angle_id=str(uuid.uuid4()),
                    workload_key=problem.workload_key,
                    depth_p=problem.depth_p,
                    gammas=gammas,
                    betas=betas,
                    approximation_ratio=wave_metrics.approximation_ratio,
                    calibrated_backend_id="local:qdk",
                    created_at=self._clock.now(),
                )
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
            **wave_metrics.to_dict(),
            "execution_mode": "LOCAL_SIM",
            "sim_duration_seconds": sim.duration_seconds,
            "optimizer_evaluations": optimizer_evals,
            "optimizer_duration_seconds": optimizer_seconds,
            "gate_count": bundle.gate_count,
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

    def _run_real_qpu(
        self,
        job: QuantumJob,
        problem: WarehouseWaveProblem,
        hamiltonian: IsingHamiltonian,
        exact: ExactIsingSolution,
        gammas: Tuple[float, ...],
        betas: Tuple[float, ...],
        reused_frozen: bool,
        optimizer_evals: int,
        optimizer_seconds: float,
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

        qaoa_context_json = json.dumps(
            {
                "gammas": list(gammas),
                "betas": list(betas),
                "reused_frozen_angles": reused_frozen,
                "optimizer_evaluations": optimizer_evals,
                "optimizer_duration_seconds": optimizer_seconds,
                "gate_count": bundle.gate_count,
            }
        )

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
                metrics_json=qaoa_context_json,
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
            metrics_json=qaoa_context_json,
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
                error_message=(
                    f"Remote QPU Warehouse QAOA job ended with status {lookup.status}"
                ),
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
                error_message=(
                    "Completed QPU Warehouse QAOA job returned empty shot counts"
                ),
            )
            self._job_repo.save(failed)
            self._metrics.record_job_outcome(
                failed.workload_type,
                failed.execution_target,
                failed.backend_class_id,
                failed.outcome,
            )
            return failed

        wave_metrics = self._evaluator.evaluate(
            problem=problem,
            hamiltonian=hamiltonian,
            exact=exact,
            counts=lookup.counts,
            gammas=gammas,
            betas=betas,
            reused_frozen_angles=reused_frozen,
        )
        self._frozen_angle_repo.save(
            FrozenQaoaAngles(
                angle_id=str(uuid.uuid4()),
                workload_key=problem.workload_key,
                depth_p=problem.depth_p,
                gammas=gammas,
                betas=betas,
                approximation_ratio=wave_metrics.approximation_ratio,
                calibrated_backend_id=job.backend_class_id,
                created_at=self._clock.now(),
            )
        )
        if lookup.calibration_json is not None:
            self._artifact_store.put_text(
                f"{job.artifact_prefix}/calibration.json",
                lookup.calibration_json,
                "application/json",
            )
        payload: Dict[str, object] = {
            **wave_metrics.to_dict(),
            "execution_mode": "REAL_QPU",
            "openquantum_job_id": receipt.openquantum_job_id,
            "optimizer_evaluations": optimizer_evals,
            "optimizer_duration_seconds": optimizer_seconds,
            "gate_count": bundle.gate_count,
            "counts": lookup.counts,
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
