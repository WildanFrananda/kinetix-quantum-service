import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from application.ports.artifact_store import ArtifactStorePort
from application.ports.backend_health_repository import BackendHealthRepositoryPort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.clock import ClockPort
from application.ports.frozen_angle_repository import FrozenAngleRepositoryPort
from application.ports.job_repository import JobRepositoryPort
from application.ports.metrics_sink import MetricsSinkPort
from application.ports.qpu_client import QpuClientPort, QpuJobLookup
from application.run_fair_tie_breaker_use_case import FairTieBreakerOptions
from domain.backend_health import BackendHealthRecord
from domain.calibration_probe import CalibrationProbeEvaluator, ChshBasisCounts
from domain.enums import JobOutcome, JobStatus, WorkloadType
from domain.errors import QpuUnavailableError, QuantumDomainError
from domain.fair_tie_breaker import FairTieBreakerEvaluator
from domain.frozen_angles import FrozenQaoaAngles
from domain.grover_promo_search import GroverPromoEvaluator, PromoStackProblem
from domain.matching_dispatch import MatchingDispatchEvaluator, MatchingDispatchProblem
from domain.quantum_job import QuantumJob
from domain.warehouse_wave import WarehouseWaveEvaluator, WarehouseWaveProblem

_TERMINAL_FAILURE_STATUSES = frozenset({"failed", "canceled", "cancelled"})


@dataclass(frozen=True)
class ReconciliationResult:
    reconciled_count: int
    still_unknown_count: int
    resolved_job_ids: List[str]


class ReconcileUnknownSubmissionsUseCase:
    def __init__(
        self,
        job_repo: JobRepositoryPort,
        budget_repo: BudgetLedgerRepositoryPort,
        artifact_store: ArtifactStorePort,
        qpu_client: QpuClientPort,
        clock: ClockPort,
        metrics: MetricsSinkPort,
        health_repo: Optional[BackendHealthRepositoryPort] = None,
        frozen_angle_repo: Optional[FrozenAngleRepositoryPort] = None,
    ) -> None:
        self._job_repo = job_repo
        self._budget_repo = budget_repo
        self._artifact_store = artifact_store
        self._qpu_client = qpu_client
        self._clock = clock
        self._metrics = metrics
        self._health_repo = health_repo
        self._frozen_angle_repo = frozen_angle_repo
        self._calibration_evaluator = CalibrationProbeEvaluator()
        self._tie_evaluator = FairTieBreakerEvaluator()
        self._grover_evaluator = GroverPromoEvaluator()
        self._warehouse_evaluator = WarehouseWaveEvaluator()
        self._matching_evaluator = MatchingDispatchEvaluator()

    def execute(self, max_jobs: int = 20) -> ReconciliationResult:
        limit = max_jobs if max_jobs > 0 else 20
        resolved_ids: List[str] = []
        still_unknown = 0

        unknown_jobs = self._job_repo.list_jobs(
            limit=limit,
            status=JobStatus.SUBMIT_UNKNOWN,
        )
        for job in unknown_jobs:
            outcome = self._reconcile_submit_unknown(job)
            if outcome == "resolved":
                resolved_ids.append(job.job_id)
            elif outcome == "unknown":
                still_unknown += 1

        remaining = limit - len(resolved_ids)
        if remaining > 0:
            deferred_jobs: List[QuantumJob] = []
            deferred_jobs.extend(
                self._job_repo.list_jobs(
                    limit=remaining,
                    status=JobStatus.RUNNING_ON_QPU,
                )
            )
            if len(deferred_jobs) < remaining:
                deferred_jobs.extend(
                    self._job_repo.list_jobs(
                        limit=remaining - len(deferred_jobs),
                        status=JobStatus.SUBMITTED,
                    )
                )
            for job in deferred_jobs:
                if self._poll_deferred_job(job):
                    resolved_ids.append(job.job_id)

        return ReconciliationResult(
            reconciled_count=len(resolved_ids),
            still_unknown_count=still_unknown,
            resolved_job_ids=resolved_ids,
        )

    def _reconcile_submit_unknown(self, job: QuantumJob) -> str:
        now = self._clock.now()
        window = self._budget_repo.get_or_create_active_window(now)
        meta = self._parse_metrics_dict(job.metrics_json)

        expected_labels = self._extract_string_list(meta.get("expected_circuit_labels"))
        if (
            job.workload_type is WorkloadType.CALIBRATION_PROBE
            and expected_labels
        ):
            return self._reconcile_calibration_probe_unknown(
                job=job,
                window_id=window.window_id,
                meta=meta,
                expected_labels=expected_labels,
                now=now,
            )

        qpu_job_name = f"kinetix-{job.job_id}"
        try:
            lookup: Optional[QpuJobLookup]
            if job.openquantum_job_id:
                lookup = self._qpu_client.get_job_status(job.openquantum_job_id)
            else:
                lookup = self._qpu_client.find_submitted_job_by_name(qpu_job_name)
        except QpuUnavailableError:
            return "unknown"

        if lookup is None:
            self._revert_unsubmitted_budget(job, window.window_id, now)
            failed = job.transition(
                next_status=JobStatus.FAILED,
                updated_at=now,
                outcome=JobOutcome.FAILED,
                spent_millicredits=0,
                error_code="SUBMIT_NOT_FOUND_ON_RECONCILE",
                error_message="Job was not recorded by Open Quantum after timeout",
            )
            self._job_repo.save(failed)
            self._record_outcome(failed)
            return "resolved"

        status_lower = lookup.status.lower()
        if status_lower in _TERMINAL_FAILURE_STATUSES:
            self._revert_unsubmitted_budget(job, window.window_id, now)
            failed = job.transition(
                next_status=JobStatus.FAILED,
                updated_at=now,
                outcome=JobOutcome.FAILED,
                spent_millicredits=0,
                openquantum_job_id=lookup.openquantum_job_id,
                error_code="QPU_JOB_FAILED",
                error_message=f"Remote QPU job ended with status {lookup.status}",
            )
            self._job_repo.save(failed)
            self._record_outcome(failed)
            return "resolved"

        committed_spend = self._ensure_spend_committed(job, window.window_id, now)
        if status_lower == "completed":
            self._finalize_single_circuit_completion(
                job=job,
                lookup=lookup,
                spent_millicredits=committed_spend,
                now=now,
            )
            return "resolved"

        running = job.transition(
            next_status=JobStatus.RUNNING_ON_QPU,
            updated_at=now,
            outcome=JobOutcome.UNSPECIFIED,
            spent_millicredits=committed_spend,
            openquantum_job_id=lookup.openquantum_job_id,
            error_code="",
            error_message="",
        )
        self._job_repo.save(running)
        return "resolved"

    def _reconcile_calibration_probe_unknown(
        self,
        job: QuantumJob,
        window_id: str,
        meta: Dict[str, object],
        expected_labels: List[str],
        now: datetime,
    ) -> str:
        known_ids = self._extract_string_map(meta.get("openquantum_job_ids"))
        circuit_quotes = self._extract_int_map(meta.get("circuit_quotes"))
        include_ghz4 = bool(meta.get("include_ghz4", "ghz4" in expected_labels))

        lookups: Dict[str, Optional[QpuJobLookup]] = {}
        for label in expected_labels:
            try:
                if label in known_ids:
                    lookups[label] = self._qpu_client.get_job_status(known_ids[label])
                else:
                    lookups[label] = self._qpu_client.find_submitted_job_by_name(
                        f"kinetix-{job.job_id}-{label}"
                    )
            except QpuUnavailableError:
                return "unknown"

        found_ids: Dict[str, str] = {
            label: item.openquantum_job_id
            for label, item in lookups.items()
            if item is not None
        }
        if not found_ids:
            self._revert_unsubmitted_budget(job, window_id, now)
            failed = job.transition(
                next_status=JobStatus.FAILED,
                updated_at=now,
                outcome=JobOutcome.FAILED,
                spent_millicredits=0,
                error_code="SUBMIT_NOT_FOUND_ON_RECONCILE",
                error_message="Calibration probe circuits were not recorded by Open Quantum",
            )
            self._job_repo.save(failed)
            self._record_outcome(failed)
            return "resolved"

        missing_labels = [
            label for label in expected_labels if lookups.get(label) is None
        ]
        found_quote = sum(circuit_quotes.get(label, 0) for label in found_ids)
        if missing_labels:
            if job.spent_millicredits > 0:
                refund_amount = max(0, job.spent_millicredits - found_quote)
                if refund_amount > 0:
                    refunded = self._budget_repo.refund_millicredits(
                        window_id=window_id,
                        spent_millicredits=refund_amount,
                        now=now,
                    )
                    self._metrics.record_budget_window(refunded)
            else:
                committed = self._budget_repo.commit_millicredits(
                    window_id=window_id,
                    reserved_millicredits=job.max_millicredits_limit,
                    actual_spent_millicredits=found_quote,
                    now=now,
                )
                self._metrics.record_budget_window(committed)

            failed = job.transition(
                next_status=JobStatus.FAILED,
                updated_at=now,
                outcome=JobOutcome.FAILED,
                spent_millicredits=found_quote,
                openquantum_job_id=found_ids.get("bell"),
                metrics_json=json.dumps(
                    {
                        "openquantum_job_ids": found_ids,
                        "missing_circuit_labels": missing_labels,
                        "expected_circuit_labels": expected_labels,
                        "circuit_quotes": circuit_quotes,
                        "include_ghz4": include_ghz4,
                    }
                ),
                error_code="PARTIAL_SUBMIT_INCOMPLETE",
                error_message=(
                    "Partial calibration probe missing circuits: "
                    + ", ".join(missing_labels)
                ),
            )
            self._job_repo.save(failed)
            self._record_outcome(failed)
            return "resolved"

        committed_spend = self._ensure_spend_committed(job, window_id, now)
        complete_lookups: Dict[str, QpuJobLookup] = {
            label: item for label, item in lookups.items() if item is not None
        }
        self._finalize_calibration_probe(
            job=job,
            lookups=complete_lookups,
            expected_labels=expected_labels,
            circuit_quotes=circuit_quotes,
            include_ghz4=include_ghz4,
            spent_millicredits=committed_spend,
            now=now,
            allow_running_transition=True,
        )
        return "resolved"

    def _poll_deferred_job(self, job: QuantumJob) -> bool:
        now = self._clock.now()
        meta = self._parse_metrics_dict(job.metrics_json)
        known_ids = self._extract_string_map(meta.get("openquantum_job_ids"))
        if (
            job.workload_type is WorkloadType.CALIBRATION_PROBE
            and known_ids
        ):
            expected_labels = (
                self._extract_string_list(meta.get("expected_circuit_labels"))
                or list(known_ids.keys())
            )
            circuit_quotes = self._extract_int_map(meta.get("circuit_quotes"))
            include_ghz4 = bool(meta.get("include_ghz4", "ghz4" in known_ids))
            lookups: Dict[str, QpuJobLookup] = {}
            for label in expected_labels:
                oq_id = known_ids.get(label)
                if not oq_id:
                    return False
                try:
                    lookups[label] = self._qpu_client.get_job_status(oq_id)
                except QpuUnavailableError:
                    return False
            return self._finalize_calibration_probe(
                job=job,
                lookups=lookups,
                expected_labels=expected_labels,
                circuit_quotes=circuit_quotes,
                include_ghz4=include_ghz4,
                spent_millicredits=job.spent_millicredits,
                now=now,
                allow_running_transition=(job.status is JobStatus.SUBMITTED),
            )

        if not job.openquantum_job_id:
            return False

        try:
            lookup = self._qpu_client.get_job_status(job.openquantum_job_id)
        except QpuUnavailableError:
            return False

        status_lower = lookup.status.lower()
        if status_lower in _TERMINAL_FAILURE_STATUSES:
            failed = job.transition(
                next_status=JobStatus.FAILED,
                updated_at=now,
                outcome=JobOutcome.FAILED,
                error_code="QPU_JOB_FAILED",
                error_message=f"Remote QPU job ended with status {lookup.status}",
            )
            self._job_repo.save(failed)
            self._record_outcome(failed)
            return True

        if status_lower == "completed":
            self._finalize_single_circuit_completion(
                job=job,
                lookup=lookup,
                spent_millicredits=job.spent_millicredits,
                now=now,
            )
            return True

        if job.status is JobStatus.SUBMITTED:
            running = job.transition(
                next_status=JobStatus.RUNNING_ON_QPU,
                updated_at=now,
                outcome=JobOutcome.UNSPECIFIED,
            )
            self._job_repo.save(running)
        return False

    def _finalize_calibration_probe(
        self,
        job: QuantumJob,
        lookups: Dict[str, QpuJobLookup],
        expected_labels: List[str],
        circuit_quotes: Dict[str, int],
        include_ghz4: bool,
        spent_millicredits: int,
        now: datetime,
        allow_running_transition: bool,
    ) -> bool:
        submitted_ids = {
            label: lookup.openquantum_job_id for label, lookup in lookups.items()
        }
        for label, lookup in lookups.items():
            if lookup.status.lower() in _TERMINAL_FAILURE_STATUSES:
                failed = job.transition(
                    next_status=JobStatus.FAILED,
                    updated_at=now,
                    outcome=JobOutcome.FAILED,
                    spent_millicredits=spent_millicredits,
                    openquantum_job_id=submitted_ids.get("bell"),
                    error_code="QPU_JOB_FAILED",
                    error_message=(
                        f"Remote QPU probe circuit {label} "
                        f"ended with status {lookup.status}"
                    ),
                )
                self._job_repo.save(failed)
                self._record_outcome(failed)
                return True

        if any(lookup.status.lower() != "completed" for lookup in lookups.values()):
            if allow_running_transition:
                running = job.transition(
                    next_status=JobStatus.RUNNING_ON_QPU,
                    updated_at=now,
                    outcome=JobOutcome.UNSPECIFIED,
                    spent_millicredits=spent_millicredits,
                    openquantum_job_id=submitted_ids.get("bell"),
                    metrics_json=json.dumps(
                        {
                            "openquantum_job_ids": submitted_ids,
                            "expected_circuit_labels": expected_labels,
                            "circuit_quotes": circuit_quotes,
                            "include_ghz4": include_ghz4,
                        }
                    ),
                    error_code="",
                    error_message="",
                )
                self._job_repo.save(running)
            return False

        counts_by_label: Dict[str, Dict[str, int]] = {}
        for label, lookup in lookups.items():
            if lookup.counts is None or sum(lookup.counts.values()) <= 0:
                failed = job.transition(
                    next_status=JobStatus.FAILED,
                    updated_at=now,
                    outcome=JobOutcome.QPU_UNAVAILABLE,
                    spent_millicredits=spent_millicredits,
                    openquantum_job_id=submitted_ids.get("bell"),
                    error_code="QPU_RESULT_UNAVAILABLE",
                    error_message=(
                        f"Completed QPU probe circuit {label} returned empty shot counts"
                    ),
                )
                self._job_repo.save(failed)
                self._record_outcome(failed)
                return True
            counts_by_label[label] = lookup.counts
            if lookup.calibration_json is not None:
                self._artifact_store.put_text(
                    f"{job.artifact_prefix}/{label}_calibration.json",
                    lookup.calibration_json,
                    "application/json",
                )

        probe_metrics = self._calibration_evaluator.evaluate(
            bell_counts=counts_by_label["bell"],
            basis_counts=ChshBasisCounts(
                ab=counts_by_label["chsh_ab"],
                ab_prime=counts_by_label["chsh_ab_prime"],
                a_prime_b=counts_by_label["chsh_a_prime_b"],
                a_prime_b_prime=counts_by_label["chsh_a_prime_b_prime"],
            ),
            shots_per_circuit=job.shots,
            ghz4_counts=counts_by_label["ghz4"] if include_ghz4 else None,
        )
        payload: Dict[str, object] = {
            **probe_metrics.to_dict(),
            "execution_mode": "REAL_QPU",
            "openquantum_job_ids": submitted_ids,
            "counts": counts_by_label,
        }
        metrics_json = json.dumps(payload)
        self._artifact_store.put_text(
            f"{job.artifact_prefix}/result.json",
            metrics_json,
            "application/json",
        )
        completed = job.transition(
            next_status=JobStatus.COMPLETED,
            updated_at=now,
            outcome=JobOutcome.COMPLETED,
            spent_millicredits=spent_millicredits,
            openquantum_job_id=submitted_ids.get("bell"),
            metrics_json=metrics_json,
            error_code="",
            error_message="",
        )
        self._job_repo.save(completed)
        if self._health_repo is not None:
            health_record = BackendHealthRecord(
                backend_class_id=completed.backend_class_id,
                status=probe_metrics.health_status,
                latest_chsh_s=probe_metrics.chsh_abs_s,
                latest_bell_fidelity=probe_metrics.bell_fidelity,
                last_probed_at=now,
                last_job_id=completed.job_id,
            )
            self._health_repo.upsert(health_record)
            self._metrics.record_backend_health(health_record)
        self._record_outcome(completed)
        return True

    def _finalize_single_circuit_completion(
        self,
        job: QuantumJob,
        lookup: QpuJobLookup,
        spent_millicredits: int,
        now: datetime,
    ) -> None:
        if lookup.counts is None or sum(lookup.counts.values()) <= 0:
            failed = job.transition(
                next_status=JobStatus.FAILED,
                updated_at=now,
                outcome=JobOutcome.QPU_UNAVAILABLE,
                spent_millicredits=spent_millicredits,
                openquantum_job_id=lookup.openquantum_job_id,
                error_code="QPU_RESULT_UNAVAILABLE",
                error_message="Completed QPU job returned empty shot counts",
            )
            self._job_repo.save(failed)
            self._record_outcome(failed)
            return

        try:
            payload = self._build_single_circuit_payload(
                job=job,
                lookup=lookup,
                counts=lookup.counts,
                now=now,
            )
        except QuantumDomainError as exc:
            failed = job.transition(
                next_status=JobStatus.FAILED,
                updated_at=now,
                outcome=JobOutcome.FAILED,
                spent_millicredits=spent_millicredits,
                openquantum_job_id=lookup.openquantum_job_id,
                error_code="EVALUATION_FAILED",
                error_message=str(exc),
            )
            self._job_repo.save(failed)
            self._record_outcome(failed)
            return

        metrics_payload = json.dumps(payload)
        self._artifact_store.put_text(
            f"{job.artifact_prefix}/result.json",
            metrics_payload,
            "application/json",
        )
        if lookup.calibration_json is not None:
            self._artifact_store.put_text(
                f"{job.artifact_prefix}/calibration.json",
                lookup.calibration_json,
                "application/json",
            )
        completed = job.transition(
            next_status=JobStatus.COMPLETED,
            updated_at=now,
            outcome=JobOutcome.COMPLETED,
            spent_millicredits=spent_millicredits,
            openquantum_job_id=lookup.openquantum_job_id,
            metrics_json=metrics_payload,
            error_code="",
            error_message="",
        )
        self._job_repo.save(completed)
        self._record_outcome(completed)

    def _build_single_circuit_payload(
        self,
        job: QuantumJob,
        lookup: QpuJobLookup,
        counts: Dict[str, int],
        now: datetime,
    ) -> Dict[str, object]:
        meta = self._parse_metrics_dict(job.metrics_json)

        if job.workload_type is WorkloadType.FAIR_TIE_BREAKER:
            tie_options = FairTieBreakerOptions.from_payload_json(
                job.anonymized_payload_json
            )
            tie_metrics = self._tie_evaluator.evaluate_from_counts(
                num_candidates=tie_options.num_candidates,
                counts=counts,
                audit_seed_id=lookup.openquantum_job_id,
            )
            return {
                **tie_metrics.to_dict(),
                "execution_mode": "REAL_QPU",
                "openquantum_job_id": lookup.openquantum_job_id,
            }

        if job.workload_type is WorkloadType.GROVER_PROMO_SEARCH:
            grover_problem = PromoStackProblem.from_payload_json(
                job.anonymized_payload_json
            )
            baseline = self._grover_evaluator.solve_classical_baseline(grover_problem)
            raw_iters = meta.get("iterations")
            iterations = (
                int(raw_iters)
                if isinstance(raw_iters, int) and not isinstance(raw_iters, bool)
                else (
                    grover_problem.iterations
                    if grover_problem.iterations is not None
                    else baseline.optimal_iterations
                )
            )
            grover_metrics = self._grover_evaluator.evaluate(
                problem=grover_problem,
                baseline=baseline,
                iterations=iterations,
                counts=counts,
                resource_estimate=None,
            )
            return {
                **grover_metrics.to_dict(),
                "execution_mode": "REAL_QPU",
                "openquantum_job_id": lookup.openquantum_job_id,
            }

        if job.workload_type is WorkloadType.WAREHOUSE_WAVE_QAOA:
            wave_problem = WarehouseWaveProblem.from_payload_json(
                job.anonymized_payload_json
            )
            hamiltonian = wave_problem.to_ising_hamiltonian()
            exact = self._warehouse_evaluator.solve_exact(hamiltonian)
            gammas = self._extract_float_tuple(meta.get("gammas"), wave_problem.depth_p)
            betas = self._extract_float_tuple(meta.get("betas"), wave_problem.depth_p)
            reused_frozen = bool(meta.get("reused_frozen_angles", False))
            wave_metrics = self._warehouse_evaluator.evaluate(
                problem=wave_problem,
                hamiltonian=hamiltonian,
                exact=exact,
                counts=counts,
                gammas=gammas,
                betas=betas,
                reused_frozen_angles=reused_frozen,
            )
            if self._frozen_angle_repo is not None:
                self._frozen_angle_repo.save(
                    FrozenQaoaAngles(
                        angle_id=str(uuid.uuid4()),
                        workload_key=wave_problem.workload_key,
                        depth_p=wave_problem.depth_p,
                        gammas=gammas,
                        betas=betas,
                        approximation_ratio=wave_metrics.approximation_ratio,
                        calibrated_backend_id=job.backend_class_id,
                        created_at=now,
                    )
                )
            return {
                **wave_metrics.to_dict(),
                "execution_mode": "REAL_QPU",
                "openquantum_job_id": lookup.openquantum_job_id,
                "optimizer_evaluations": meta.get("optimizer_evaluations", 0),
                "optimizer_duration_seconds": meta.get(
                    "optimizer_duration_seconds", 0.0
                ),
                "gate_count": meta.get("gate_count", 0),
                "counts": counts,
            }

        if job.workload_type is WorkloadType.MATCHING_DISPATCH_QAOA:
            matching_problem = MatchingDispatchProblem.from_payload_json(
                job.anonymized_payload_json
            )
            gammas = self._extract_float_tuple(
                meta.get("gammas"), matching_problem.depth_p
            )
            betas = self._extract_float_tuple(
                meta.get("betas"), matching_problem.depth_p
            )
            reused_frozen = bool(meta.get("reused_frozen_angles", False))
            dispatch_metrics = self._matching_evaluator.evaluate(
                problem=matching_problem,
                counts=counts,
                gammas=gammas,
                betas=betas,
                reused_frozen_angles=reused_frozen,
            )
            if self._frozen_angle_repo is not None:
                self._frozen_angle_repo.save(
                    FrozenQaoaAngles(
                        angle_id=str(uuid.uuid4()),
                        workload_key=matching_problem.workload_key,
                        depth_p=matching_problem.depth_p,
                        gammas=gammas,
                        betas=betas,
                        approximation_ratio=(
                            dispatch_metrics.feasible_approximation_ratio or 0.0
                        ),
                        calibrated_backend_id=job.backend_class_id,
                        created_at=now,
                    )
                )
            return {
                **dispatch_metrics.to_dict(),
                "execution_mode": "REAL_QPU",
                "openquantum_job_id": lookup.openquantum_job_id,
                "optimizer_evaluations": meta.get("optimizer_evaluations", 0),
                "optimizer_duration_seconds": meta.get(
                    "optimizer_duration_seconds", 0.0
                ),
                "gate_count": meta.get("gate_count", 0),
                "counts": counts,
            }

        return {
            "counts": counts,
            "execution_mode": "REAL_QPU",
            "openquantum_job_id": lookup.openquantum_job_id,
        }

    def _revert_unsubmitted_budget(
        self,
        job: QuantumJob,
        window_id: str,
        now: datetime,
    ) -> None:
        if job.spent_millicredits > 0:
            refunded = self._budget_repo.refund_millicredits(
                window_id=window_id,
                spent_millicredits=job.spent_millicredits,
                now=now,
            )
            self._metrics.record_budget_window(refunded)
            return
        if job.max_millicredits_limit > 0:
            released = self._budget_repo.release_millicredits(
                window_id=window_id,
                reserved_millicredits=job.max_millicredits_limit,
                now=now,
            )
            self._metrics.record_budget_window(released)

    def _ensure_spend_committed(
        self,
        job: QuantumJob,
        window_id: str,
        now: datetime,
    ) -> int:
        if job.spent_millicredits > 0:
            return job.spent_millicredits
        committed = self._budget_repo.commit_millicredits(
            window_id=window_id,
            reserved_millicredits=job.max_millicredits_limit,
            actual_spent_millicredits=job.quoted_millicredits,
            now=now,
        )
        self._metrics.record_budget_window(committed)
        return job.quoted_millicredits

    def _record_outcome(self, job: QuantumJob) -> None:
        self._metrics.record_job_outcome(
            job.workload_type,
            job.execution_target,
            job.backend_class_id,
            job.outcome,
        )

    @staticmethod
    def _parse_metrics_dict(raw_json: str) -> Dict[str, object]:
        if not raw_json or not raw_json.strip():
            return {}
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            return {}
        if not isinstance(parsed, dict):
            return {}
        return {str(k): v for k, v in parsed.items()}

    @staticmethod
    def _extract_string_list(raw: object) -> List[str]:
        if not isinstance(raw, list):
            return []
        return [str(item) for item in raw if isinstance(item, str) and item]

    @staticmethod
    def _extract_string_map(raw: object) -> Dict[str, str]:
        if not isinstance(raw, dict):
            return {}
        return {
            str(k): str(v)
            for k, v in raw.items()
            if isinstance(k, str) and isinstance(v, str) and v
        }

    @staticmethod
    def _extract_int_map(raw: object) -> Dict[str, int]:
        if not isinstance(raw, dict):
            return {}
        result: Dict[str, int] = {}
        for k, v in raw.items():
            if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool):
                result[k] = v
        return result

    @staticmethod
    def _extract_float_tuple(raw: object, depth_p: int) -> Tuple[float, ...]:
        if isinstance(raw, list) and len(raw) == depth_p:
            values: List[float] = []
            for item in raw:
                if isinstance(item, (int, float)) and not isinstance(item, bool):
                    values.append(float(item))
            if len(values) == depth_p:
                return tuple(values)
        return tuple(0.0 for _ in range(depth_p))
