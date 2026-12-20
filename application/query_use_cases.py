from dataclasses import dataclass
from typing import Dict, List, Optional

from application.ports.artifact_store import ArtifactStorePort
from application.ports.backend_health_repository import BackendHealthRepositoryPort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.clock import ClockPort
from application.ports.job_repository import JobRepositoryPort
from domain.backend_health import BackendHealthRecord
from domain.budget_ledger import BudgetLedgerWindow
from domain.enums import JobStatus, WorkloadType
from domain.errors import ArtifactNotFoundError, JobNotFoundError
from domain.quantum_job import QuantumJob

_CALIBRATION_LABELS = (
    "bell",
    "ghz4",
    "chsh_ab",
    "chsh_ab_prime",
    "chsh_a_prime_b",
    "chsh_a_prime_b_prime",
)
_ALLOWED_ARTIFACT_CONTENT_TYPES: Dict[str, str] = {
    "circuit.qasm": "text/plain; charset=utf-8",
    "circuit.ll": "text/plain; charset=utf-8",
    "source.qs": "text/plain; charset=utf-8",
    "result.json": "application/json; charset=utf-8",
    "calibration.json": "application/json; charset=utf-8",
    **{f"{label}.qasm": "text/plain; charset=utf-8" for label in _CALIBRATION_LABELS},
    **{f"{label}.ll": "text/plain; charset=utf-8" for label in _CALIBRATION_LABELS},
    **{
        f"{label}_calibration.json": "application/json; charset=utf-8"
        for label in _CALIBRATION_LABELS
    },
}


@dataclass(frozen=True)
class QuantumArtifactContent:
    filename: str
    content_type: str
    content: str


class GetQuantumJobUseCase:
    def __init__(self, job_repo: JobRepositoryPort) -> None:
        self._job_repo = job_repo

    def execute(self, job_id: str) -> QuantumJob:
        job = self._job_repo.get_by_id(job_id)
        if job is None:
            raise JobNotFoundError(f"Quantum job not found: {job_id}")
        return job


class ListQuantumJobsUseCase:
    def __init__(self, job_repo: JobRepositoryPort) -> None:
        self._job_repo = job_repo

    def execute(
        self,
        limit: int = 20,
        workload_type: Optional[WorkloadType] = None,
        status: Optional[JobStatus] = None,
    ) -> List[QuantumJob]:
        effective_limit = limit if limit > 0 else 20
        return self._job_repo.list_jobs(
            limit=min(effective_limit, 200),
            workload_type=workload_type,
            status=status,
        )


class GetBudgetSummaryUseCase:
    def __init__(
        self,
        budget_repo: BudgetLedgerRepositoryPort,
        clock: ClockPort,
    ) -> None:
        self._budget_repo = budget_repo
        self._clock = clock

    def execute(self) -> BudgetLedgerWindow:
        return self._budget_repo.get_or_create_active_window(self._clock.now())


class ListBackendHealthUseCase:
    def __init__(self, health_repo: BackendHealthRepositoryPort) -> None:
        self._health_repo = health_repo

    def execute(self) -> List[BackendHealthRecord]:
        return self._health_repo.list_all()


class GetQuantumArtifactUseCase:
    def __init__(
        self,
        job_repo: JobRepositoryPort,
        artifact_store: ArtifactStorePort,
    ) -> None:
        self._job_repo = job_repo
        self._artifact_store = artifact_store

    def execute(self, job_id: str, filename: str) -> QuantumArtifactContent:
        content_type = _ALLOWED_ARTIFACT_CONTENT_TYPES.get(filename)
        if content_type is None:
            raise ArtifactNotFoundError(f"Unsupported artifact name: {filename}")
        job = self._job_repo.get_by_id(job_id)
        if job is None:
            raise JobNotFoundError(f"Quantum job not found: {job_id}")
        prefix = job.artifact_prefix.rstrip("/")
        if not prefix:
            raise ArtifactNotFoundError(f"Job {job_id} has no artifact prefix")
        key = f"{prefix}/{filename}"
        try:
            content = self._artifact_store.get_text(key)
        except KeyError as exc:
            raise ArtifactNotFoundError(f"Artifact not found: {key}") from exc
        return QuantumArtifactContent(
            filename=filename,
            content_type=content_type,
            content=content,
        )

    def list_available(self, job: QuantumJob) -> List[str]:
        prefix = job.artifact_prefix.rstrip("/")
        if not prefix:
            return []
        key_prefix = f"{prefix}/"
        stored_keys = self._artifact_store.list_keys(key_prefix)
        present: List[str] = []
        for key in stored_keys:
            if not key.startswith(key_prefix):
                continue
            name = key[len(key_prefix) :]
            if "/" in name:
                continue
            if name in _ALLOWED_ARTIFACT_CONTENT_TYPES:
                present.append(name)
        return present
