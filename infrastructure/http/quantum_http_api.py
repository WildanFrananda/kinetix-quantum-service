import json
import uuid
from dataclasses import dataclass
from http import HTTPStatus
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import parse_qs, unquote

from application.capture_shadow_snapshot_use_case import (
    CaptureMatchingShadowUseCase,
    CaptureWarehouseShadowUseCase,
)
from application.preview_quote_use_case import (
    PreviewQuantumQuoteCommand,
    PreviewQuantumQuoteUseCase,
    QuantumQuotePreview,
)
from application.query_use_cases import (
    GetBudgetSummaryUseCase,
    GetQuantumArtifactUseCase,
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
from domain.budget_ledger import BudgetLedgerWindow
from domain.enums import ExecutionTarget, JobStatus, WorkloadType
from domain.errors import (
    ArtifactNotFoundError,
    BudgetLimitExceededError,
    JobNotFoundError,
    QpuUnavailableError,
    QuantumDomainError,
    QubitLimitExceededError,
    ShadowFeedUnavailableError,
)
from domain.quantum_job import QuantumJob
from domain.shadow_feed import MatchingShadowSnapshot, WarehouseShadowSnapshot

_WORKLOAD_BY_NAME: Dict[str, WorkloadType] = {
    item.value: item for item in WorkloadType
}
_TARGET_BY_NAME: Dict[str, ExecutionTarget] = {
    item.value: item for item in ExecutionTarget
}
_STATUS_BY_NAME: Dict[str, JobStatus] = {item.value: item for item in JobStatus}


@dataclass(frozen=True)
class HttpResponse:
    status: HTTPStatus
    content_type: str
    body: bytes
    route_template: str
    extra_headers: Tuple[Tuple[str, str], ...] = ()


class QuantumHttpRouter:
    def __init__(
        self,
        submit_job: SubmitQuantumJobUseCase,
        get_job: GetQuantumJobUseCase,
        list_jobs: ListQuantumJobsUseCase,
        get_budget: GetBudgetSummaryUseCase,
        list_health: ListBackendHealthUseCase,
        reconcile_unknown: ReconcileUnknownSubmissionsUseCase,
        get_artifact: GetQuantumArtifactUseCase,
        preview_quote: PreviewQuantumQuoteUseCase,
        capture_warehouse_shadow: Optional[CaptureWarehouseShadowUseCase] = None,
        capture_matching_shadow: Optional[CaptureMatchingShadowUseCase] = None,
    ) -> None:
        self._submit_job = submit_job
        self._get_job = get_job
        self._list_jobs = list_jobs
        self._get_budget = get_budget
        self._list_health = list_health
        self._reconcile_unknown = reconcile_unknown
        self._get_artifact = get_artifact
        self._preview_quote = preview_quote
        self._capture_warehouse_shadow = capture_warehouse_shadow
        self._capture_matching_shadow = capture_matching_shadow

    def handle_get(self, path: str, query: str) -> Optional[HttpResponse]:
        if path == "/api/v1/quantum/budget":
            window = self._get_budget.execute()
            return self._json_response(
                HTTPStatus.OK,
                self._serialize_budget(window),
                "/api/v1/quantum/budget",
            )

        if path == "/api/v1/quantum/backends/health":
            records = self._list_health.execute()
            return self._json_response(
                HTTPStatus.OK,
                {"backends": [self._serialize_health(item) for item in records]},
                "/api/v1/quantum/backends/health",
            )

        if path == "/api/v1/quantum/jobs":
            return self._handle_list_jobs(query)

        if path == "/api/v1/quantum/shadow/warehouse":
            return self._handle_warehouse_shadow(query)

        if path == "/api/v1/quantum/shadow/matching":
            return self._handle_matching_shadow(query)

        if path.startswith("/api/v1/quantum/jobs/"):
            suffix = path[len("/api/v1/quantum/jobs/") :]
            parts = [unquote(part) for part in suffix.split("/") if part]
            if len(parts) == 1:
                return self._handle_get_job(parts[0])
            if len(parts) == 3 and parts[1] == "artifacts":
                return self._handle_get_artifact(parts[0], parts[2])

        return None

    def handle_post(
        self,
        path: str,
        raw_body: bytes,
        headers: Mapping[str, str],
    ) -> Optional[HttpResponse]:
        if path == "/api/v1/quantum/jobs/quote":
            return self._handle_preview_quote(raw_body)
        if path == "/api/v1/quantum/jobs/reconcile":
            return self._handle_reconcile(raw_body)
        if path == "/api/v1/quantum/jobs":
            return self._handle_submit_job(raw_body, headers)
        return None

    def _handle_list_jobs(self, query: str) -> HttpResponse:
        route = "/api/v1/quantum/jobs"
        params = parse_qs(query, keep_blank_values=False)
        limit = 50
        raw_limit = params.get("limit", [""])[0].strip()
        if raw_limit:
            try:
                limit = int(raw_limit)
            except ValueError:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_argument",
                    "limit must be an integer",
                    route,
                )

        workload: Optional[WorkloadType] = None
        raw_workload = params.get("workloadType", [""])[0].strip()
        if raw_workload:
            workload = _WORKLOAD_BY_NAME.get(raw_workload)
            if workload is None:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_argument",
                    f"Unsupported workloadType: {raw_workload}",
                    route,
                )

        status: Optional[JobStatus] = None
        raw_status = params.get("status", [""])[0].strip()
        if raw_status:
            status = _STATUS_BY_NAME.get(raw_status)
            if status is None:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_argument",
                    f"Unsupported status: {raw_status}",
                    route,
                )

        jobs = self._list_jobs.execute(
            limit=limit,
            workload_type=workload,
            status=status,
        )
        return self._json_response(
            HTTPStatus.OK,
            {"jobs": [self._serialize_job(item) for item in jobs]},
            route,
        )

    def _handle_get_job(self, job_id: str) -> HttpResponse:
        route = "/api/v1/quantum/jobs/:jobId"
        try:
            job = self._get_job.execute(job_id)
        except JobNotFoundError as exc:
            return self._error_response(
                HTTPStatus.NOT_FOUND,
                "not_found",
                str(exc),
                route,
            )
        return self._json_response(
            HTTPStatus.OK,
            self._serialize_job(job),
            route,
        )

    def _handle_get_artifact(self, job_id: str, filename: str) -> HttpResponse:
        route = "/api/v1/quantum/jobs/:jobId/artifacts/:name"
        try:
            artifact = self._get_artifact.execute(job_id, filename)
        except (JobNotFoundError, ArtifactNotFoundError) as exc:
            return self._error_response(
                HTTPStatus.NOT_FOUND,
                "not_found",
                str(exc),
                route,
            )
        return HttpResponse(
            status=HTTPStatus.OK,
            content_type=artifact.content_type,
            body=artifact.content.encode("utf-8"),
            route_template=route,
            extra_headers=(
                (
                    "Content-Disposition",
                    f'attachment; filename="{artifact.filename}"',
                ),
            ),
        )

    def _handle_preview_quote(self, raw_body: bytes) -> HttpResponse:
        route = "/api/v1/quantum/jobs/quote"
        payload = self._parse_json_object(raw_body)
        if payload is None:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_json",
                "Request body must be a JSON object",
                route,
            )

        workload = _WORKLOAD_BY_NAME.get(str(payload.get("workloadType", "")).strip())
        if workload is None:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                "workloadType must be a valid Quantum workload",
                route,
            )

        raw_target = str(payload.get("executionTarget", "LOCAL_SIM")).strip()
        target = _TARGET_BY_NAME.get(raw_target)
        if target is None:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                f"Unsupported executionTarget: {raw_target}",
                route,
            )

        shots = self._parse_positive_int(payload.get("shots", 256))
        if shots is None:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                "shots must be a positive integer",
                route,
            )

        max_limit = self._parse_non_negative_int(payload.get("maxMillicreditsLimit", 0))
        if max_limit is None:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                "maxMillicreditsLimit must be a non-negative integer",
                route,
            )

        backend_class_id = str(payload.get("backendClassId", "local:qdk")).strip()
        anonymized_obj = payload.get("anonymizedPayload")
        if anonymized_obj is None:
            anonymized_payload_json = "{}"
        elif isinstance(anonymized_obj, dict):
            anonymized_payload_json = json.dumps(anonymized_obj, sort_keys=True)
        elif isinstance(anonymized_obj, str):
            anonymized_payload_json = anonymized_obj.strip() or "{}"
        else:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                "anonymizedPayload must be a JSON object or JSON string",
                route,
            )

        try:
            preview = self._preview_quote.execute(
                PreviewQuantumQuoteCommand(
                    workload_type=workload,
                    execution_target=target,
                    backend_class_id=backend_class_id,
                    shots=shots,
                    max_millicredits_limit=max_limit,
                    anonymized_payload_json=anonymized_payload_json,
                )
            )
        except (QuantumDomainError, ValueError) as exc:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                str(exc),
                route,
            )
        except QpuUnavailableError as exc:
            return self._error_response(
                HTTPStatus.BAD_GATEWAY,
                "qpu_unavailable",
                str(exc),
                route,
            )

        return self._json_response(
            HTTPStatus.OK,
            self._serialize_quote_preview(preview),
            route,
        )

    def _handle_submit_job(
        self,
        raw_body: bytes,
        headers: Mapping[str, str],
    ) -> HttpResponse:
        route = "/api/v1/quantum/jobs"
        payload = self._parse_json_object(raw_body)
        if payload is None:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_json",
                "Request body must be a JSON object",
                route,
            )

        workload = _WORKLOAD_BY_NAME.get(str(payload.get("workloadType", "")).strip())
        if workload is None:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                "workloadType must be a valid Quantum workload",
                route,
            )

        raw_target = str(payload.get("executionTarget", "LOCAL_SIM")).strip()
        target = _TARGET_BY_NAME.get(raw_target)
        if target is None:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                f"Unsupported executionTarget: {raw_target}",
                route,
            )

        shots = self._parse_positive_int(payload.get("shots", 256))
        if shots is None:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                "shots must be a positive integer",
                route,
            )

        max_limit = self._parse_non_negative_int(payload.get("maxMillicreditsLimit", 0))
        if max_limit is None:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                "maxMillicreditsLimit must be a non-negative integer",
                route,
            )

        if target == ExecutionTarget.REAL_QPU:
            confirm_quote = payload.get("confirmQuote")
            if confirm_quote is not True:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "quote_confirmation_required",
                    "REAL_QPU execution requires explicit confirmQuote=true after reviewing live Spark quote",
                    route,
                )
            if max_limit <= 0:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_argument",
                    "REAL_QPU execution requires positive maxMillicreditsLimit",
                    route,
                )

        raw_idempotency = str(payload.get("idempotencyKey", "")).strip()
        if target == ExecutionTarget.REAL_QPU and not raw_idempotency:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                "idempotencyKey is required for REAL_QPU execution",
                route,
            )
        idempotency_key = raw_idempotency or f"backoffice-{uuid.uuid4()}"
        backend_class_id = str(
            payload.get(
                "backendClassId",
                "local:qdk" if target == ExecutionTarget.LOCAL_SIM else "",
            )
        ).strip()
        if target == ExecutionTarget.REAL_QPU and not backend_class_id:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                "backendClassId is required for REAL_QPU execution",
                route,
            )

        anonymized_obj = payload.get("anonymizedPayload")
        if anonymized_obj is None:
            anonymized_payload_json = "{}"
        elif isinstance(anonymized_obj, dict):
            anonymized_payload_json = json.dumps(anonymized_obj, sort_keys=True)
        elif isinstance(anonymized_obj, str):
            anonymized_payload_json = anonymized_obj.strip() or "{}"
        else:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                "anonymizedPayload must be a JSON object or JSON string",
                route,
            )

        requested_by = (
            headers.get("X-Kinetix-Actor", "").strip()
            or headers.get("x-kinetix-actor", "").strip()
            or "backoffice-staff"
        )

        try:
            job = self._submit_job.execute(
                SubmitQuantumJobCommand(
                    idempotency_key=idempotency_key,
                    workload_type=workload,
                    execution_target=target,
                    backend_class_id=backend_class_id or "local:qdk",
                    shots=shots,
                    max_millicredits_limit=max_limit,
                    anonymized_payload_json=anonymized_payload_json,
                    requested_by=requested_by,
                )
            )
        except (
            BudgetLimitExceededError,
            QubitLimitExceededError,
            QuantumDomainError,
            ValueError,
        ) as exc:
            return self._error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_argument",
                str(exc),
                route,
            )

        return self._json_response(
            HTTPStatus.CREATED,
            self._serialize_job(job),
            route,
        )

    def _handle_reconcile(self, raw_body: bytes) -> HttpResponse:
        route = "/api/v1/quantum/jobs/reconcile"
        max_jobs = 20
        if raw_body.strip():
            payload = self._parse_json_object(raw_body)
            if payload is None:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_json",
                    "Request body must be a JSON object",
                    route,
                )
            parsed_max = self._parse_positive_int(payload.get("maxJobs", 20))
            if parsed_max is None:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_argument",
                    "maxJobs must be a positive integer",
                    route,
                )
            max_jobs = parsed_max

        result = self._reconcile_unknown.execute(max_jobs=max_jobs)
        return self._json_response(
            HTTPStatus.OK,
            {
                "reconciledCount": result.reconciled_count,
                "stillUnknownCount": result.still_unknown_count,
                "resolvedJobIds": list(result.resolved_job_ids),
            },
            route,
        )

    def _handle_warehouse_shadow(self, query: str) -> HttpResponse:
        route = "/api/v1/quantum/shadow/warehouse"
        if self._capture_warehouse_shadow is None:
            return self._error_response(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "shadow_feed_unconfigured",
                "Warehouse shadow feed is not configured",
                route,
            )
        params = parse_qs(query, keep_blank_values=False)
        max_tasks = 6
        raw_max = params.get("maxTasks", [""])[0].strip()
        if raw_max:
            try:
                max_tasks = int(raw_max)
            except ValueError:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_argument",
                    "maxTasks must be an integer",
                    route,
                )
            if max_tasks < 2 or max_tasks > 16:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_argument",
                    "maxTasks must be between 2 and 16",
                    route,
                )
        try:
            snapshot = self._capture_warehouse_shadow.execute(max_tasks=max_tasks)
        except ShadowFeedUnavailableError as exc:
            return self._error_response(
                HTTPStatus.BAD_GATEWAY,
                "shadow_feed_unavailable",
                str(exc),
                route,
            )
        return self._json_response(
            HTTPStatus.OK,
            self._serialize_warehouse_shadow(snapshot),
            route,
        )

    def _handle_matching_shadow(self, query: str) -> HttpResponse:
        route = "/api/v1/quantum/shadow/matching"
        if self._capture_matching_shadow is None:
            return self._error_response(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "shadow_feed_unconfigured",
                "Matching shadow feed is not configured",
                route,
            )
        params = parse_qs(query, keep_blank_values=False)
        max_orders = 3
        max_couriers = 3
        raw_orders = params.get("maxOrders", [""])[0].strip()
        if raw_orders:
            try:
                max_orders = int(raw_orders)
            except ValueError:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_argument",
                    "maxOrders must be an integer",
                    route,
                )
            if max_orders < 2 or max_orders > 4:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_argument",
                    "maxOrders must be between 2 and 4",
                    route,
                )
        raw_couriers = params.get("maxCouriers", [""])[0].strip()
        if raw_couriers:
            try:
                max_couriers = int(raw_couriers)
            except ValueError:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_argument",
                    "maxCouriers must be an integer",
                    route,
                )
            if max_couriers < 2 or max_couriers > 4:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_argument",
                    "maxCouriers must be between 2 and 4",
                    route,
                )
        try:
            snapshot = self._capture_matching_shadow.execute(
                max_orders=max_orders,
                max_couriers=max_couriers,
            )
        except ShadowFeedUnavailableError as exc:
            return self._error_response(
                HTTPStatus.BAD_GATEWAY,
                "shadow_feed_unavailable",
                str(exc),
                route,
            )
        return self._json_response(
            HTTPStatus.OK,
            self._serialize_matching_shadow(snapshot),
            route,
        )

    @staticmethod
    def _serialize_warehouse_shadow(
        snapshot: WarehouseShadowSnapshot,
    ) -> Dict[str, object]:
        return {
            "source": snapshot.source,
            "capturedAt": snapshot.captured_at.isoformat(),
            "totalPendingTasks": snapshot.total_pending_tasks,
            "capturedTasksCount": len(snapshot.tasks),
            "sufficientForQaoa": snapshot.sufficient_for_qaoa,
            "reason": snapshot.reason,
            "payload": snapshot.payload,
        }

    @staticmethod
    def _serialize_matching_shadow(
        snapshot: MatchingShadowSnapshot,
    ) -> Dict[str, object]:
        return {
            "source": snapshot.source,
            "capturedAt": snapshot.captured_at.isoformat(),
            "totalPendingOrders": snapshot.total_pending_orders,
            "totalOnlineCouriers": snapshot.total_online_couriers,
            "capturedOrdersCount": len(snapshot.orders),
            "capturedCouriersCount": len(snapshot.couriers),
            "sufficientForQaoa": snapshot.sufficient_for_qaoa,
            "reason": snapshot.reason,
            "payload": snapshot.payload,
        }

    @staticmethod
    def _parse_json_object(raw_body: bytes) -> Optional[Dict[str, object]]:
        if not raw_body.strip():
            return {}
        try:
            parsed: object = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            return None
        if not isinstance(parsed, dict):
            return None
        return {str(k): v for k, v in parsed.items()}

    @staticmethod
    def _parse_positive_int(value: object) -> Optional[int]:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value if value > 0 else None
        return None

    @staticmethod
    def _parse_non_negative_int(value: object) -> Optional[int]:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value if value >= 0 else None
        return None

    @staticmethod
    def _serialize_budget(window: BudgetLedgerWindow) -> Dict[str, object]:
        return {
            "windowId": window.window_id,
            "windowStart": window.window_start.isoformat(),
            "windowEnd": window.window_end.isoformat(),
            "millicreditsAllocated": window.millicredits_allocated,
            "millicreditsReserved": window.millicredits_reserved,
            "millicreditsSpent": window.millicredits_spent,
            "millicreditsRemaining": window.millicredits_remaining,
            "maxMillicreditsPerJob": window.max_millicredits_per_job,
        }

    @staticmethod
    def _serialize_health(record: BackendHealthRecord) -> Dict[str, object]:
        return {
            "backendClassId": record.backend_class_id,
            "status": record.status.value,
            "latestChshS": record.latest_chsh_s,
            "latestBellFidelity": record.latest_bell_fidelity,
            "lastProbedAt": record.last_probed_at.isoformat(),
            "lastJobId": record.last_job_id,
        }

    @staticmethod
    def _serialize_quote_preview(preview: QuantumQuotePreview) -> Dict[str, object]:
        return {
            "workloadType": preview.workload_type.value,
            "executionTarget": preview.execution_target.value,
            "backendClassId": preview.backend_class_id,
            "shots": preview.shots,
            "circuitsCount": preview.circuits_count,
            "quotedMillicredits": preview.quoted_millicredits,
            "planName": preview.plan_name,
            "priorityName": preview.priority_name,
            "windowRemainingMillicredits": preview.window_remaining_millicredits,
            "maxMillicreditsPerJob": preview.max_millicredits_per_job,
            "withinBudget": preview.within_budget,
            "reason": preview.reason,
        }

    def _serialize_job(self, job: QuantumJob) -> Dict[str, object]:
        parsed_metrics: object
        try:
            parsed_metrics = json.loads(job.metrics_json) if job.metrics_json else {}
        except json.JSONDecodeError:
            parsed_metrics = {}
        artifacts: List[str] = self._get_artifact.list_available(job)
        return {
            "jobId": job.job_id,
            "idempotencyKey": job.idempotency_key,
            "workloadType": job.workload_type.value,
            "executionTarget": job.execution_target.value,
            "backendClassId": job.backend_class_id,
            "shots": job.shots,
            "numQubits": job.num_qubits,
            "status": job.status.value,
            "outcome": job.outcome.value,
            "maxMillicreditsLimit": job.max_millicredits_limit,
            "quotedMillicredits": job.quoted_millicredits,
            "spentMillicredits": job.spent_millicredits,
            "openquantumJobId": job.openquantum_job_id,
            "qsSha256": job.qs_sha256,
            "artifactPrefix": job.artifact_prefix,
            "metrics": parsed_metrics,
            "errorCode": job.error_code,
            "errorMessage": job.error_message,
            "requestedBy": job.requested_by,
            "createdAt": job.created_at.isoformat(),
            "updatedAt": job.updated_at.isoformat(),
            "availableArtifacts": artifacts,
        }

    @staticmethod
    def _json_response(
        status: HTTPStatus,
        payload: Dict[str, object],
        route_template: str,
    ) -> HttpResponse:
        return HttpResponse(
            status=status,
            content_type="application/json; charset=utf-8",
            body=json.dumps(payload, sort_keys=True).encode("utf-8"),
            route_template=route_template,
        )

    @classmethod
    def _error_response(
        cls,
        status: HTTPStatus,
        code: str,
        message: str,
        route_template: str,
    ) -> HttpResponse:
        return cls._json_response(
            status,
            {"error": code, "message": message},
            route_template,
        )
