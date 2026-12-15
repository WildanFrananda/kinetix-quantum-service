from abc import ABC, abstractmethod
from typing import List, Optional

from domain.enums import JobStatus, WorkloadType
from domain.quantum_job import QuantumJob


class JobRepositoryPort(ABC):
    @abstractmethod
    def save(self, job: QuantumJob) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_by_id(self, job_id: str) -> Optional[QuantumJob]:
        raise NotImplementedError

    @abstractmethod
    def get_by_idempotency_key(self, idempotency_key: str) -> Optional[QuantumJob]:
        raise NotImplementedError

    @abstractmethod
    def list_jobs(
        self,
        limit: int,
        workload_type: Optional[WorkloadType] = None,
        status: Optional[JobStatus] = None,
    ) -> List[QuantumJob]:
        raise NotImplementedError
