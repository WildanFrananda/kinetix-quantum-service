import json
import uuid
from typing import Dict, List, Sequence, Tuple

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
from domain.ising_model import IsingHamiltonian
from domain.matching_dispatch import (
    MatchingDispatchEvaluator,
    MatchingDispatchMetrics,
    MatchingDispatchProblem,
)
from domain.quantum_job import QuantumJob

_TERMINAL_FAILURE_STATUSES = frozenset({"failed", "canceled", "cancelled"})


class RunMatchingDispatchQaoaUseCase:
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
        self._evaluator = MatchingDispatchEvaluator()

    def execute_for_job(self, job: QuantumJob) -> QuantumJob:
        problem = MatchingDispatchProblem.from_payload_json(
            job.anonymized_payload_json
        )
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
            warm = self._qaoa_optimizer.optimize(hamiltonian, problem.depth_p)
            gammas = warm.gammas
            betas = warm.betas
            optimizer_evals = warm.optimizer_evaluations
            optimizer_seconds = warm.duration_seconds

        entrypoint = hamiltonian.build_qsharp_entrypoint(gammas, betas)
        if active_job.execution_target is ExecutionTarget.LOCAL_SIM:
            return self._run_local(
                job=active_job,
                problem=problem,
                hamiltonian=hamiltonian,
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
            gammas=gammas,
            betas=betas,
            reused_frozen=reused_frozen,
            optimizer_evals=optimizer_evals,
            optimizer_seconds=optimizer_seconds,
            entrypoint=entrypoint,
        )

    def run_lambda_sensitivity_sweep(
        self,
        base_problem: MatchingDispatchProblem,
        lambda_values: Sequence[float],
        shots: int = 512,
    ) -> List[Dict[str, object]]:
        QuantumJob.validate_local_sim_qubits(
            base_problem.num_qubits,
            self._max_local_sim_qubits,
        )
        rows: List[Dict[str, object]] = []
        for lam in lambda_values:
            variant = base_problem.with_penalties(
                lambda_order=lam,
                lambda_courier=lam,
                lambda_capacity=lam * 1.5,
            )
            hamiltonian = variant.to_ising_hamiltonian()
            warm = self._qaoa_optimizer.optimize(hamiltonian, variant.depth_p)
            entrypoint = hamiltonian.build_qsharp_entrypoint(warm.gammas, warm.betas)
            sim = self._local_simulator.simulate_entrypoint(
                entrypoint=entrypoint,
                shots=shots,
            )
            metrics: MatchingDispatchMetrics = self._evaluator.evaluate(
                problem=variant,
                counts=sim.counts,
                gammas=warm.gammas,
                betas=warm.betas,
                reused_frozen_angles=False,
            )
            rows.append(
                {
                    "lambda": lam,
                    "feasible_solution_rate": metrics.feasible_solution_rate,
                    "mean_feasible_distance_km": metrics.mean_feasible_distance_km,
                    "best_feasible_distance_km": (
                        None
                        if metrics.best_feasible_qaoa is None
                        else metrics.best_feasible_qaoa.total_distance_km
                    ),
                    "greedy_distance_km": (
                        None
                        if metrics.greedy_fifo is None
                        else metrics.greedy_fifo.total_distance_km
                    ),
                    "hungarian_distance_km": metrics.hungarian_exact.total_distance_km,
                }
            )
        return rows

    def _run_local(
        self,
        job: QuantumJob,
        problem: MatchingDispatchProblem,
        hamiltonian: IsingHamiltonian,
        gammas: Tuple[float, ...],
        betas: Tuple[float, ...],
        reused_frozen: bool,
        optimizer_evals: int,
        optimizer_seconds: float,
        entrypoint: str,
    ) -> QuantumJob:
        sim = self._local_simulator.simulate_entrypoint(
            entrypoint=entrypoint,
            shots=job.shots,
        )
        self._metrics.record_local_sim_duration(
            WorkloadType.MATCHING_DISPATCH_QAOA,
            sim.duration_seconds,
        )

        dispatch_metrics = self._evaluator.evaluate(
            problem=problem,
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
                    approximation_ratio=(
                        dispatch_metrics.feasible_approximation_ratio or 0.0
                    ),
                    calibrated_backend_id="local:qdk",
                    created_at=self._clock.now(),
                )
            )

        qs_sha256 = job.qs_sha256
        gate_count = 0
        if hamiltonian.num_qubits <= 12:
            bundle = self._local_simulator.compile_entrypoint(
                entrypoint=entrypoint,
                version=OpenQasmVersion.V2_0,
            )
            qs_sha256 = bundle.qs_sha256
            gate_count = bundle.gate_count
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
            **dispatch_metrics.to_dict(),
            "execution_mode": "LOCAL_SIM",
            "sim_duration_seconds": sim.duration_seconds,
            "optimizer_evaluations": optimizer_evals,
            "optimizer_duration_seconds": optimizer_seconds,
            "gate_count": gate_count,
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
            qs_sha256=qs_sha256,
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
        problem: MatchingDispatchProblem,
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
                    f"Remote QPU Matching QAOA job ended with status {lookup.status}"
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
                    "Completed QPU Matching QAOA job returned empty shot counts"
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

        dispatch_metrics = self._evaluator.evaluate(
            problem=problem,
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
                approximation_ratio=(
                    dispatch_metrics.feasible_approximation_ratio or 0.0
                ),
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
            **dispatch_metrics.to_dict(),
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
