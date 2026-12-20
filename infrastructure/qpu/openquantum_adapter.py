import json
import time
from typing import Dict, Optional

import requests
from openquantum_sdk.auth import ClientCredentials, ClientCredentialsAuth
from openquantum_sdk.clients import (
    APIError,
    JobCreate,
    JobPreparationCreate,
    ManagementClient,
    SchedulerClient,
)

from application.ports.qpu_client import (
    QpuClientPort,
    QpuJobLookup,
    QpuQuote,
    QpuSubmissionReceipt,
)
from domain.errors import QpuUnavailableError, SubmitUnknownError

_TERMINAL_FAILURE_STATUSES = frozenset({"failed", "canceled", "cancelled"})
_DEFAULT_DOWNLOAD_TIMEOUT_SECONDS = 30.0
_MAX_LIST_PAGES = 100


class OpenQuantumQpuAdapter(QpuClientPort):
    def __init__(
        self,
        client_id: str,
        client_secret: str,
        job_subcategory_id: str,
    ) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        self._job_subcategory_id = job_subcategory_id

    def prepare_and_quote(
        self,
        job_name: str,
        backend_class_id: str,
        qasm: str,
        shots: int,
    ) -> QpuQuote:
        auth = self._build_auth()
        mgmt = ManagementClient(auth=auth)
        scheduler = SchedulerClient(auth=auth)
        try:
            org_id = self._resolve_organization_id(mgmt)
            upload_id = scheduler.upload_job_input(file_content=qasm.encode("utf-8"))
            prep_req = JobPreparationCreate(
                organization_id=org_id,
                backend_class_id=backend_class_id,
                name=job_name,
                upload_endpoint_id=upload_id,
                job_subcategory_id=self._job_subcategory_id,
                shots=shots,
                configuration_data={},
            )
            prep_resp = scheduler.prepare_job(prep_req)
            prep_result = scheduler.wait_for_preparation(
                preparation_id=prep_resp.id,
                timeout=180,
                interval=2.0,
                verbose=False,
            )
            selection = scheduler.choose_plan_and_priority(
                prep_result,
                execution_plan="auto",
                queue_priority="auto",
                prefer_public=True,
            )
            return QpuQuote(
                preparation_id=str(prep_resp.id),
                execution_plan_id=str(selection.execution_plan_id),
                queue_priority_id=str(selection.queue_priority_id),
                plan_name=str(selection.plan_name),
                priority_name=str(selection.priority_name),
                quoted_millicredits=int(round(float(selection.total_cost) * 1000)),
            )
        except (APIError, requests.RequestException, TimeoutError, RuntimeError) as exc:
            raise QpuUnavailableError(f"Open Quantum preparation failed: {exc}") from exc
        finally:
            scheduler.close()
            mgmt.close()

    def submit_prepared(self, quote: QpuQuote) -> QpuSubmissionReceipt:
        auth = self._build_auth()
        mgmt = ManagementClient(auth=auth)
        scheduler = SchedulerClient(auth=auth)
        try:
            org_id = self._resolve_organization_id(mgmt)
            job_create = JobCreate(
                job_preparation_id=quote.preparation_id,
                execution_plan_id=quote.execution_plan_id,
                queue_priority_id=quote.queue_priority_id,
                organization_id=org_id,
            )
            created = scheduler.create_job(job_create)
            return QpuSubmissionReceipt(
                openquantum_job_id=str(created.id),
                status=str(created.status),
            )
        except (requests.Timeout, requests.ConnectionError, TimeoutError) as exc:
            raise SubmitUnknownError(
                f"Ambiguous timeout while submitting job to Open Quantum: {exc}"
            ) from exc
        except (APIError, requests.RequestException, RuntimeError) as exc:
            raise QpuUnavailableError(f"Open Quantum submission failed: {exc}") from exc
        finally:
            scheduler.close()
            mgmt.close()

    def wait_for_completion(
        self,
        openquantum_job_id: str,
        timeout_seconds: int = 600,
    ) -> QpuJobLookup:
        auth = self._build_auth()
        scheduler = SchedulerClient(auth=auth)
        deadline = time.monotonic() + float(max(1, timeout_seconds))
        try:
            completed = scheduler.wait_for_job(
                job_id=openquantum_job_id,
                timeout=timeout_seconds,
                interval=5.0,
                verbose=False,
                raise_on_failure=False,
            )
            return self._build_lookup_from_job(
                item=completed,
                fallback_name="",
                deadline=deadline,
            )
        except (
            APIError,
            requests.RequestException,
            TimeoutError,
            RuntimeError,
            ValueError,
        ) as exc:
            raise QpuUnavailableError(
                f"Open Quantum job completion wait failed: {exc}"
            ) from exc
        finally:
            scheduler.close()

    def get_job_status(self, openquantum_job_id: str) -> QpuJobLookup:
        auth = self._build_auth()
        scheduler = SchedulerClient(auth=auth)
        deadline = time.monotonic() + _DEFAULT_DOWNLOAD_TIMEOUT_SECONDS
        try:
            item = scheduler.get_job(openquantum_job_id)
            return self._build_lookup_from_job(
                item=item,
                fallback_name="",
                deadline=deadline,
            )
        except (
            APIError,
            requests.RequestException,
            TimeoutError,
            RuntimeError,
            ValueError,
        ) as exc:
            raise QpuUnavailableError(
                f"Open Quantum job status lookup failed: {exc}"
            ) from exc
        finally:
            scheduler.close()

    def find_submitted_job_by_name(self, job_name: str) -> Optional[QpuJobLookup]:
        auth = self._build_auth()
        scheduler = SchedulerClient(auth=auth)
        deadline = time.monotonic() + _DEFAULT_DOWNLOAD_TIMEOUT_SECONDS
        cursor: Optional[str] = None
        seen_cursors: set[str] = set()
        try:
            for _ in range(_MAX_LIST_PAGES):
                page = scheduler.list_jobs(limit=50, cursor=cursor)
                jobs = getattr(page, "jobs", getattr(page, "items", []))
                for item in jobs:
                    if str(getattr(item, "name", "")) != job_name:
                        continue
                    return self._build_lookup_from_job(
                        item=item,
                        fallback_name=job_name,
                        deadline=deadline,
                    )
                pagination = getattr(page, "pagination", None)
                next_cursor = getattr(pagination, "next_cursor", None)
                if not isinstance(next_cursor, str) or not next_cursor:
                    break
                if next_cursor in seen_cursors:
                    break
                seen_cursors.add(next_cursor)
                cursor = next_cursor
            return None
        except (
            APIError,
            requests.RequestException,
            TimeoutError,
            RuntimeError,
            ValueError,
        ) as exc:
            raise QpuUnavailableError(
                f"Open Quantum reconciliation lookup failed: {exc}"
            ) from exc
        finally:
            scheduler.close()

    def _build_lookup_from_job(
        self,
        item: object,
        fallback_name: str,
        deadline: float,
    ) -> QpuJobLookup:
        job_id = str(getattr(item, "id", ""))
        name = str(getattr(item, "name", None) or fallback_name)
        status = str(getattr(item, "status", ""))
        status_lower = status.lower()
        if status_lower in _TERMINAL_FAILURE_STATUSES:
            return QpuJobLookup(
                openquantum_job_id=job_id,
                name=name,
                status=status,
                counts=None,
                calibration_json=None,
            )

        counts: Optional[Dict[str, int]] = None
        calibration_json: Optional[str] = None
        if status_lower == "completed":
            output_url = getattr(item, "output_data_url", None)
            if isinstance(output_url, str) and output_url:
                raw_output = self._download_json(output_url, deadline)
                counts = self._parse_counts(raw_output)
            cal_url = getattr(item, "calibration_data_url", None)
            if isinstance(cal_url, str) and cal_url:
                raw_cal = self._download_json(cal_url, deadline)
                calibration_json = json.dumps(raw_cal, default=str)

        return QpuJobLookup(
            openquantum_job_id=job_id,
            name=name,
            status=status,
            counts=counts,
            calibration_json=calibration_json,
        )

    def _download_json(self, url: str, deadline: float) -> object:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("Timed out before downloading QPU job artifact")
        resp = requests.get(url, timeout=remaining)
        resp.raise_for_status()
        parsed: object = resp.json()
        return parsed

    def _build_auth(self) -> ClientCredentialsAuth:
        return ClientCredentialsAuth(
            creds=ClientCredentials(
                client_id=self._client_id,
                client_secret=self._client_secret,
            )
        )

    def _resolve_organization_id(self, mgmt: ManagementClient) -> str:
        orgs_page = mgmt.list_user_organizations()
        if not orgs_page.organizations:
            raise QpuUnavailableError("No Open Quantum organizations available")
        return str(orgs_page.organizations[0].id)

    def _parse_counts(self, raw_output: object) -> Dict[str, int]:
        if isinstance(raw_output, dict):
            for key in ("counts", "histogram", "results"):
                nested = raw_output.get(key)
                if isinstance(nested, dict):
                    return {
                        str(k).replace(" ", ""): int(v)
                        for k, v in nested.items()
                        if isinstance(v, (int, float))
                    }
            return {
                str(k).replace(" ", ""): int(v)
                for k, v in raw_output.items()
                if isinstance(v, (int, float))
            }
        return {}
