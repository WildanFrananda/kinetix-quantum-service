from abc import ABC, abstractmethod

from domain.backend_health import BackendHealthRecord
from domain.budget_ledger import BudgetLedgerWindow
from domain.enums import ExecutionTarget, JobOutcome, WorkloadType


class MetricsSinkPort(ABC):
    @abstractmethod
    def record_job_outcome(
        self,
        workload_type: WorkloadType,
        execution_target: ExecutionTarget,
        backend_class_id: str,
        outcome: JobOutcome,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def record_local_sim_duration(
        self,
        workload_type: WorkloadType,
        duration_seconds: float,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def record_budget_window(self, window: BudgetLedgerWindow) -> None:
        raise NotImplementedError

    @abstractmethod
    def record_backend_health(self, record: BackendHealthRecord) -> None:
        raise NotImplementedError
