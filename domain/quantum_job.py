from dataclasses import dataclass, replace
from datetime import datetime
from typing import Dict, FrozenSet, Optional

from domain.enums import ExecutionTarget, JobOutcome, JobStatus, WorkloadType
from domain.errors import InvalidStateTransitionError, QubitLimitExceededError

_ALLOWED_TRANSITIONS: Dict[JobStatus, FrozenSet[JobStatus]] = {
    JobStatus.PENDING: frozenset(
        {
            JobStatus.OPTIMIZING_LOCAL,
            JobStatus.QUOTED,
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.BUDGET_EXCEEDED,
        }
    ),
    JobStatus.OPTIMIZING_LOCAL: frozenset(
        {
            JobStatus.QUOTED,
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.BUDGET_EXCEEDED,
        }
    ),
    JobStatus.QUOTED: frozenset(
        {
            JobStatus.SUBMITTED,
            JobStatus.BUDGET_EXCEEDED,
            JobStatus.SUBMIT_UNKNOWN,
            JobStatus.FAILED,
        }
    ),
    JobStatus.SUBMITTED: frozenset(
        {
            JobStatus.RUNNING_ON_QPU,
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.SUBMIT_UNKNOWN,
        }
    ),
    JobStatus.RUNNING_ON_QPU: frozenset(
        {
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.SUBMIT_UNKNOWN,
        }
    ),
    JobStatus.SUBMIT_UNKNOWN: frozenset(
        {
            JobStatus.SUBMITTED,
            JobStatus.RUNNING_ON_QPU,
            JobStatus.COMPLETED,
            JobStatus.FAILED,
        }
    ),
    JobStatus.COMPLETED: frozenset(),
    JobStatus.FAILED: frozenset(),
    JobStatus.BUDGET_EXCEEDED: frozenset(),
}


@dataclass(frozen=True)
class QuantumJob:
    job_id: str
    idempotency_key: str
    workload_type: WorkloadType
    execution_target: ExecutionTarget
    backend_class_id: str
    shots: int
    num_qubits: int
    status: JobStatus
    outcome: JobOutcome
    max_millicredits_limit: int
    quoted_millicredits: int
    spent_millicredits: int
    openquantum_job_id: Optional[str]
    qs_sha256: str
    artifact_prefix: str
    anonymized_payload_json: str
    metrics_json: str
    error_code: str
    error_message: str
    requested_by: str
    created_at: datetime
    updated_at: datetime

    def transition(
        self,
        next_status: JobStatus,
        updated_at: datetime,
        outcome: Optional[JobOutcome] = None,
        quoted_millicredits: Optional[int] = None,
        spent_millicredits: Optional[int] = None,
        openquantum_job_id: Optional[str] = None,
        qs_sha256: Optional[str] = None,
        artifact_prefix: Optional[str] = None,
        metrics_json: Optional[str] = None,
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> "QuantumJob":
        allowed = _ALLOWED_TRANSITIONS.get(self.status, frozenset())
        if next_status not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition quantum job from {self.status.value} to {next_status.value}"
            )
        return replace(
            self,
            status=next_status,
            outcome=self.outcome if outcome is None else outcome,
            quoted_millicredits=(
                self.quoted_millicredits
                if quoted_millicredits is None
                else quoted_millicredits
            ),
            spent_millicredits=(
                self.spent_millicredits
                if spent_millicredits is None
                else spent_millicredits
            ),
            openquantum_job_id=(
                self.openquantum_job_id
                if openquantum_job_id is None
                else openquantum_job_id
            ),
            qs_sha256=self.qs_sha256 if qs_sha256 is None else qs_sha256,
            artifact_prefix=(
                self.artifact_prefix if artifact_prefix is None else artifact_prefix
            ),
            metrics_json=self.metrics_json if metrics_json is None else metrics_json,
            error_code=self.error_code if error_code is None else error_code,
            error_message=self.error_message if error_message is None else error_message,
            updated_at=updated_at,
        )

    @staticmethod
    def validate_local_sim_qubits(num_qubits: int, max_local_sim_qubits: int) -> None:
        if num_qubits <= 0:
            raise QubitLimitExceededError("num_qubits must be positive")
        if num_qubits > max_local_sim_qubits:
            raise QubitLimitExceededError(
                f"Local simulation requested {num_qubits} qubits, exceeding cap of {max_local_sim_qubits}"
            )
