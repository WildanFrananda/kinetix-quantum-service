from typing import List, Optional

from application.ports.backend_health_repository import BackendHealthRepositoryPort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.clock import ClockPort
from application.ports.job_repository import JobRepositoryPort
from domain.backend_health import BackendHealthRecord
from domain.budget_ledger import BudgetLedgerWindow
from domain.enums import JobStatus, WorkloadType
from domain.errors import JobNotFoundError
from domain.quantum_job import QuantumJob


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
