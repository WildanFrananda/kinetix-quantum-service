from typing import Dict, Optional

import grpc

from application.query_use_cases import (
    GetBudgetSummaryUseCase,
    GetQuantumJobUseCase,
    ListBackendHealthUseCase,
    ListQuantumJobsUseCase,
)
from application.reconcile_unknown_jobs_use_case import (
    ReconcileUnknownSubmissionsUseCase,
)
from application.submit_job_use_case import (
    SubmitQuantumJobCommand,
    SubmitQuantumJobUseCase,
)
from domain.backend_health import BackendHealthRecord
from domain.enums import (
    BackendHealthStatus,
    ExecutionTarget,
    JobOutcome,
    JobStatus,
    WorkloadType,
)
from domain.errors import JobNotFoundError
from domain.quantum_job import QuantumJob
from infrastructure.grpc.generated.quantum.v1 import quantum_pb2, quantum_pb2_grpc

_PROTO_TO_EXECUTION_TARGET: Dict[
    quantum_pb2.ExecutionTarget.ValueType, ExecutionTarget
] = {
    quantum_pb2.EXECUTION_TARGET_LOCAL_SIM: ExecutionTarget.LOCAL_SIM,
    quantum_pb2.EXECUTION_TARGET_REAL_QPU: ExecutionTarget.REAL_QPU,
}

_EXECUTION_TARGET_TO_PROTO: Dict[
    ExecutionTarget, quantum_pb2.ExecutionTarget.ValueType
] = {v: k for k, v in _PROTO_TO_EXECUTION_TARGET.items()}

_PROTO_TO_WORKLOAD_TYPE: Dict[
    quantum_pb2.WorkloadType.ValueType, WorkloadType
] = {
    quantum_pb2.WORKLOAD_TYPE_CALIBRATION_PROBE: WorkloadType.CALIBRATION_PROBE,
    quantum_pb2.WORKLOAD_TYPE_FAIR_TIE_BREAKER: WorkloadType.FAIR_TIE_BREAKER,
    quantum_pb2.WORKLOAD_TYPE_GROVER_PROMO_SEARCH: WorkloadType.GROVER_PROMO_SEARCH,
    quantum_pb2.WORKLOAD_TYPE_WAREHOUSE_WAVE_QAOA: WorkloadType.WAREHOUSE_WAVE_QAOA,
    quantum_pb2.WORKLOAD_TYPE_MATCHING_DISPATCH_QAOA: WorkloadType.MATCHING_DISPATCH_QAOA,
}

_WORKLOAD_TYPE_TO_PROTO: Dict[
    WorkloadType, quantum_pb2.WorkloadType.ValueType
] = {v: k for k, v in _PROTO_TO_WORKLOAD_TYPE.items()}

_PROTO_TO_JOB_STATUS: Dict[quantum_pb2.JobStatus.ValueType, JobStatus] = {
    quantum_pb2.JOB_STATUS_PENDING: JobStatus.PENDING,
    quantum_pb2.JOB_STATUS_OPTIMIZING_LOCAL: JobStatus.OPTIMIZING_LOCAL,
    quantum_pb2.JOB_STATUS_QUOTED: JobStatus.QUOTED,
    quantum_pb2.JOB_STATUS_SUBMITTED: JobStatus.SUBMITTED,
    quantum_pb2.JOB_STATUS_RUNNING_ON_QPU: JobStatus.RUNNING_ON_QPU,
    quantum_pb2.JOB_STATUS_COMPLETED: JobStatus.COMPLETED,
    quantum_pb2.JOB_STATUS_FAILED: JobStatus.FAILED,
    quantum_pb2.JOB_STATUS_BUDGET_EXCEEDED: JobStatus.BUDGET_EXCEEDED,
    quantum_pb2.JOB_STATUS_SUBMIT_UNKNOWN: JobStatus.SUBMIT_UNKNOWN,
}

_JOB_STATUS_TO_PROTO: Dict[JobStatus, quantum_pb2.JobStatus.ValueType] = {
    v: k for k, v in _PROTO_TO_JOB_STATUS.items()
}

_JOB_OUTCOME_TO_PROTO: Dict[JobOutcome, quantum_pb2.JobOutcome.ValueType] = {
    JobOutcome.UNSPECIFIED: quantum_pb2.JOB_OUTCOME_UNSPECIFIED,
    JobOutcome.COMPLETED: quantum_pb2.JOB_OUTCOME_COMPLETED,
    JobOutcome.BUDGET_EXCEEDED: quantum_pb2.JOB_OUTCOME_BUDGET_EXCEEDED,
    JobOutcome.QPU_UNAVAILABLE: quantum_pb2.JOB_OUTCOME_QPU_UNAVAILABLE,
    JobOutcome.SUBMIT_UNKNOWN: quantum_pb2.JOB_OUTCOME_SUBMIT_UNKNOWN,
    JobOutcome.FAILED: quantum_pb2.JOB_OUTCOME_FAILED,
}

_BACKEND_HEALTH_TO_PROTO: Dict[
    BackendHealthStatus, quantum_pb2.BackendHealthStatus.ValueType
] = {
    BackendHealthStatus.HEALTHY: quantum_pb2.BACKEND_HEALTH_STATUS_HEALTHY,
    BackendHealthStatus.DEGRADED: quantum_pb2.BACKEND_HEALTH_STATUS_DEGRADED,
    BackendHealthStatus.UNAVAILABLE: quantum_pb2.BACKEND_HEALTH_STATUS_UNAVAILABLE,
}


class QuantumGrpcServicer(quantum_pb2_grpc.QuantumServiceServicer):
    def __init__(
        self,
        submit_job: SubmitQuantumJobUseCase,
        get_job: GetQuantumJobUseCase,
        list_jobs: ListQuantumJobsUseCase,
        get_budget: GetBudgetSummaryUseCase,
        list_health: ListBackendHealthUseCase,
        reconcile_unknown: ReconcileUnknownSubmissionsUseCase,
    ) -> None:
        self._submit_job = submit_job
        self._get_job = get_job
        self._list_jobs = list_jobs
        self._get_budget = get_budget
        self._list_health = list_health
        self._reconcile_unknown = reconcile_unknown

    def SubmitJob(
        self,
        request: quantum_pb2.SubmitJobRequest,
        context: grpc.ServicerContext,
    ) -> quantum_pb2.SubmitJobResponse:
        workload = _PROTO_TO_WORKLOAD_TYPE.get(request.workload_type)
        if workload is None:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "workload_type must be specified",
            )
            raise RuntimeError("unreachable")

        target = _PROTO_TO_EXECUTION_TARGET.get(
            request.execution_target,
            ExecutionTarget.LOCAL_SIM,
        )
        if not request.idempotency_key.strip():
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "idempotency_key is required",
            )
            raise RuntimeError("unreachable")

        if request.shots <= 0:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "shots must be positive",
            )
            raise RuntimeError("unreachable")

        command = SubmitQuantumJobCommand(
            idempotency_key=request.idempotency_key.strip(),
            workload_type=workload,
            execution_target=target,
            backend_class_id=request.backend_class_id.strip(),
            shots=int(request.shots),
            max_millicredits_limit=int(request.max_millicredits_limit),
            anonymized_payload_json=request.anonymized_payload_json or "{}",
            requested_by=request.requested_by.strip() or "system",
        )
        job = self._submit_job.execute(command)
        return quantum_pb2.SubmitJobResponse(job=self._to_proto_job(job))

    def GetJob(
        self,
        request: quantum_pb2.GetJobRequest,
        context: grpc.ServicerContext,
    ) -> quantum_pb2.GetJobResponse:
        try:
            job = self._get_job.execute(request.job_id.strip())
        except JobNotFoundError as exc:
            context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
            raise RuntimeError("unreachable") from exc
        return quantum_pb2.GetJobResponse(job=self._to_proto_job(job))

    def ListJobs(
        self,
        request: quantum_pb2.ListJobsRequest,
        context: grpc.ServicerContext,
    ) -> quantum_pb2.ListJobsResponse:
        workload: Optional[WorkloadType] = _PROTO_TO_WORKLOAD_TYPE.get(
            request.workload_type
        )
        status: Optional[JobStatus] = _PROTO_TO_JOB_STATUS.get(request.status)
        jobs = self._list_jobs.execute(
            limit=int(request.limit),
            workload_type=workload,
            status=status,
        )
        return quantum_pb2.ListJobsResponse(
            jobs=[self._to_proto_job(item) for item in jobs]
        )

    def GetBudgetSummary(
        self,
        request: quantum_pb2.GetBudgetSummaryRequest,
        context: grpc.ServicerContext,
    ) -> quantum_pb2.GetBudgetSummaryResponse:
        window = self._get_budget.execute()
        return quantum_pb2.GetBudgetSummaryResponse(
            window_id=window.window_id,
            window_start=window.window_start.isoformat(),
            window_end=window.window_end.isoformat(),
            millicredits_allocated=window.millicredits_allocated,
            millicredits_reserved=window.millicredits_reserved,
            millicredits_spent=window.millicredits_spent,
            millicredits_remaining=window.millicredits_remaining,
            max_millicredits_per_job=window.max_millicredits_per_job,
        )

    def ListBackendHealth(
        self,
        request: quantum_pb2.ListBackendHealthRequest,
        context: grpc.ServicerContext,
    ) -> quantum_pb2.ListBackendHealthResponse:
        records = self._list_health.execute()
        return quantum_pb2.ListBackendHealthResponse(
            backends=[self._to_proto_health(item) for item in records]
        )

    def ReconcileUnknownJobs(
        self,
        request: quantum_pb2.ReconcileUnknownJobsRequest,
        context: grpc.ServicerContext,
    ) -> quantum_pb2.ReconcileUnknownJobsResponse:
        result = self._reconcile_unknown.execute(max_jobs=int(request.max_jobs))
        return quantum_pb2.ReconcileUnknownJobsResponse(
            reconciled_count=result.reconciled_count,
            still_unknown_count=result.still_unknown_count,
            resolved_job_ids=result.resolved_job_ids,
        )

    def _to_proto_job(self, job: QuantumJob) -> quantum_pb2.QuantumJob:
        return quantum_pb2.QuantumJob(
            job_id=job.job_id,
            idempotency_key=job.idempotency_key,
            workload_type=_WORKLOAD_TYPE_TO_PROTO[job.workload_type],
            execution_target=_EXECUTION_TARGET_TO_PROTO[job.execution_target],
            backend_class_id=job.backend_class_id,
            shots=job.shots,
            num_qubits=job.num_qubits,
            status=_JOB_STATUS_TO_PROTO[job.status],
            outcome=_JOB_OUTCOME_TO_PROTO[job.outcome],
            max_millicredits_limit=job.max_millicredits_limit,
            quoted_millicredits=job.quoted_millicredits,
            spent_millicredits=job.spent_millicredits,
            openquantum_job_id=job.openquantum_job_id or "",
            qs_sha256=job.qs_sha256,
            artifact_prefix=job.artifact_prefix,
            metrics_json=job.metrics_json,
            error_code=job.error_code,
            error_message=job.error_message,
            created_at=job.created_at.isoformat(),
            updated_at=job.updated_at.isoformat(),
        )

    def _to_proto_health(
        self,
        record: BackendHealthRecord,
    ) -> quantum_pb2.BackendHealthRecord:
        return quantum_pb2.BackendHealthRecord(
            backend_class_id=record.backend_class_id,
            status=_BACKEND_HEALTH_TO_PROTO[record.status],
            latest_chsh_s=0.0 if record.latest_chsh_s is None else record.latest_chsh_s,
            latest_bell_fidelity=(
                0.0
                if record.latest_bell_fidelity is None
                else record.latest_bell_fidelity
            ),
            last_probed_at=record.last_probed_at.isoformat(),
            last_job_id=record.last_job_id,
        )
