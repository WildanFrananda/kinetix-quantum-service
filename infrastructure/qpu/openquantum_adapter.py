import json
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
        try:
            completed = scheduler.wait_for_job(
                job_id=openquantum_job_id,
                timeout=timeout_seconds,
                interval=5.0,
                verbose=False,
            )
            raw_output = scheduler.download_job_output(completed)
            counts = self._parse_counts(raw_output)
            calibration_json: Optional[str] = None
            if getattr(completed, "calibration_data_url", None):
                raw_cal = scheduler.download_job_calibration(completed)
                calibration_json = json.dumps(raw_cal, default=str)
            return QpuJobLookup(
                openquantum_job_id=str(completed.id),
                name=str(completed.name or ""),
                status=str(completed.status),
                counts=counts,
                calibration_json=calibration_json,
            )
        except (APIError, requests.RequestException, TimeoutError, RuntimeError) as exc:
            raise QpuUnavailableError(
                f"Open Quantum job completion wait failed: {exc}"
            ) from exc
        finally:
            scheduler.close()

    def find_submitted_job_by_name(self, job_name: str) -> Optional[QpuJobLookup]:
        auth = self._build_auth()
        scheduler = SchedulerClient(auth=auth)
        try:
            page = scheduler.list_jobs(limit=50)
            jobs = getattr(page, "jobs", getattr(page, "items", []))
            for item in jobs:
                if str(getattr(item, "name", "")) != job_name:
                    continue
                status = str(getattr(item, "status", ""))
                counts: Optional[Dict[str, int]] = None
                calibration_json: Optional[str] = None
                if status.lower() == "completed":
                    raw_output = scheduler.download_job_output(item)
                    counts = self._parse_counts(raw_output)
                    if getattr(item, "calibration_data_url", None):
                        raw_cal = scheduler.download_job_calibration(item)
                        calibration_json = json.dumps(raw_cal, default=str)
                return QpuJobLookup(
                    openquantum_job_id=str(item.id),
                    name=job_name,
                    status=status,
                    counts=counts,
                    calibration_json=calibration_json,
                )
            return None
        except (APIError, requests.RequestException, TimeoutError, RuntimeError) as exc:
            raise QpuUnavailableError(
                f"Open Quantum reconciliation lookup failed: {exc}"
            ) from exc
        finally:
            scheduler.close()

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
