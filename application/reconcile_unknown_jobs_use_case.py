import json
from dataclasses import dataclass
from typing import List

from application.ports.artifact_store import ArtifactStorePort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.clock import ClockPort
from application.ports.job_repository import JobRepositoryPort
from application.ports.metrics_sink import MetricsSinkPort
from application.ports.qpu_client import QpuClientPort
from domain.enums import JobOutcome, JobStatus
from domain.errors import QpuUnavailableError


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
    ) -> None:
        self._job_repo = job_repo
        self._budget_repo = budget_repo
        self._artifact_store = artifact_store
        self._qpu_client = qpu_client
        self._clock = clock
        self._metrics = metrics

    def execute(self, max_jobs: int = 20) -> ReconciliationResult:
        limit = max_jobs if max_jobs > 0 else 20
        unknown_jobs = self._job_repo.list_jobs(
            limit=limit,
            status=JobStatus.SUBMIT_UNKNOWN,
        )
        resolved_ids: List[str] = []
        still_unknown = 0

        for job in unknown_jobs:
            now = self._clock.now()
            window = self._budget_repo.get_or_create_active_window(now)
            qpu_job_name = f"kinetix-{job.job_id}"
            try:
                lookup = self._qpu_client.find_submitted_job_by_name(qpu_job_name)
            except QpuUnavailableError:
                still_unknown += 1
                continue

            if lookup is None:
                released = self._budget_repo.release_millicredits(
                    window_id=window.window_id,
                    reserved_millicredits=job.max_millicredits_limit,
                    now=now,
                )
                self._metrics.record_budget_window(released)
                failed = job.transition(
                    next_status=JobStatus.FAILED,
                    updated_at=now,
                    outcome=JobOutcome.FAILED,
                    error_code="SUBMIT_NOT_FOUND_ON_RECONCILE",
                    error_message="Job was not recorded by Open Quantum after timeout",
                )
                self._job_repo.save(failed)
                self._metrics.record_job_outcome(
                    failed.workload_type,
                    failed.execution_target,
                    failed.backend_class_id,
                    failed.outcome,
                )
                resolved_ids.append(job.job_id)
                continue

            status_lower = lookup.status.lower()
            if status_lower == "completed":
                committed = self._budget_repo.commit_millicredits(
                    window_id=window.window_id,
                    reserved_millicredits=job.max_millicredits_limit,
                    actual_spent_millicredits=job.quoted_millicredits,
                    now=now,
                )
                self._metrics.record_budget_window(committed)
                metrics_payload = json.dumps(
                    {
                        "counts": lookup.counts or {},
                        "execution_mode": "REAL_QPU",
                    }
                )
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
                    spent_millicredits=job.quoted_millicredits,
                    openquantum_job_id=lookup.openquantum_job_id,
                    metrics_json=metrics_payload,
                    error_code="",
                    error_message="",
                )
                self._job_repo.save(completed)
                self._metrics.record_job_outcome(
                    completed.workload_type,
                    completed.execution_target,
                    completed.backend_class_id,
                    completed.outcome,
                )
                resolved_ids.append(job.job_id)
                continue

            if status_lower in ("failed", "canceled", "cancelled"):
                released = self._budget_repo.release_millicredits(
                    window_id=window.window_id,
                    reserved_millicredits=job.max_millicredits_limit,
                    now=now,
                )
                self._metrics.record_budget_window(released)
                failed = job.transition(
                    next_status=JobStatus.FAILED,
                    updated_at=now,
                    outcome=JobOutcome.FAILED,
                    openquantum_job_id=lookup.openquantum_job_id,
                    error_code="QPU_JOB_FAILED",
                    error_message=f"Remote QPU job ended with status {lookup.status}",
                )
                self._job_repo.save(failed)
                self._metrics.record_job_outcome(
                    failed.workload_type,
                    failed.execution_target,
                    failed.backend_class_id,
                    failed.outcome,
                )
                resolved_ids.append(job.job_id)
                continue

            committed = self._budget_repo.commit_millicredits(
                window_id=window.window_id,
                reserved_millicredits=job.max_millicredits_limit,
                actual_spent_millicredits=job.quoted_millicredits,
                now=now,
            )
            self._metrics.record_budget_window(committed)
            running = job.transition(
                next_status=JobStatus.RUNNING_ON_QPU,
                updated_at=now,
                outcome=JobOutcome.UNSPECIFIED,
                spent_millicredits=job.quoted_millicredits,
                openquantum_job_id=lookup.openquantum_job_id,
                error_code="",
                error_message="",
            )
            self._job_repo.save(running)
            resolved_ids.append(job.job_id)

        return ReconciliationResult(
            reconciled_count=len(resolved_ids),
            still_unknown_count=still_unknown,
            resolved_job_ids=resolved_ids,
        )
