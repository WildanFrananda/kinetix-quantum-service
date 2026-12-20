from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class QpuQuote:
    preparation_id: str
    execution_plan_id: str
    queue_priority_id: str
    plan_name: str
    priority_name: str
    quoted_millicredits: int


@dataclass(frozen=True)
class QpuSubmissionReceipt:
    openquantum_job_id: str
    status: str


@dataclass(frozen=True)
class QpuJobLookup:
    openquantum_job_id: str
    name: str
    status: str
    counts: Optional[Dict[str, int]]
    calibration_json: Optional[str]


class QpuClientPort(ABC):
    @abstractmethod
    def prepare_and_quote(
        self,
        job_name: str,
        backend_class_id: str,
        qasm: str,
        shots: int,
    ) -> QpuQuote:
        raise NotImplementedError

    @abstractmethod
    def submit_prepared(self, quote: QpuQuote) -> QpuSubmissionReceipt:
        raise NotImplementedError

    @abstractmethod
    def wait_for_completion(
        self,
        openquantum_job_id: str,
        timeout_seconds: int = 600,
    ) -> QpuJobLookup:
        raise NotImplementedError

    @abstractmethod
    def get_job_status(self, openquantum_job_id: str) -> QpuJobLookup:
        raise NotImplementedError

    @abstractmethod
    def find_submitted_job_by_name(self, job_name: str) -> Optional[QpuJobLookup]:
        raise NotImplementedError
