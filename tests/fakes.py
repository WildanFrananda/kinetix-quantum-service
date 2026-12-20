from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from application.ports.artifact_store import ArtifactStorePort
from application.ports.backend_health_repository import BackendHealthRepositoryPort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.clock import ClockPort
from application.ports.frozen_angle_repository import FrozenAngleRepositoryPort
from application.ports.job_repository import JobRepositoryPort
from application.ports.local_simulator import (
    CompiledCircuitBundle,
    LocalSimulationResult,
    LocalSimulatorPort,
)
from application.ports.metrics_sink import MetricsSinkPort
from application.ports.qpu_client import (
    QpuClientPort,
    QpuJobLookup,
    QpuQuote,
    QpuSubmissionReceipt,
)
from domain.backend_health import BackendHealthRecord
from domain.budget_ledger import BudgetLedgerWindow
from domain.enums import (
    ExecutionTarget,
    JobOutcome,
    JobStatus,
    OpenQasmVersion,
    WorkloadType,
)
from domain.errors import QpuUnavailableError, SubmitUnknownError
from domain.frozen_angles import FrozenQaoaAngles
from domain.grover_promo_search import FaultTolerantResourceEstimate
from domain.quantum_job import QuantumJob


class FakeClock(ClockPort):
    def __init__(self, initial: Optional[datetime] = None) -> None:
        self._now = (
            initial
            if initial is not None
            else datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
        )

    def now(self) -> datetime:
        return self._now

    def advance_seconds(self, seconds: int) -> None:
        self._now = self._now + timedelta(seconds=seconds)


class InMemoryJobRepository(JobRepositoryPort):
    def __init__(self) -> None:
        self._by_id: Dict[str, QuantumJob] = {}

    def save(self, job: QuantumJob) -> None:
        self._by_id[job.job_id] = job

    def get_by_id(self, job_id: str) -> Optional[QuantumJob]:
        return self._by_id.get(job_id)

    def get_by_idempotency_key(self, idempotency_key: str) -> Optional[QuantumJob]:
        for job in self._by_id.values():
            if job.idempotency_key == idempotency_key:
                return job
        return None

    def list_jobs(
        self,
        limit: int,
        workload_type: Optional[WorkloadType] = None,
        status: Optional[JobStatus] = None,
    ) -> List[QuantumJob]:
        results: List[QuantumJob] = []
        for job in sorted(
            self._by_id.values(),
            key=lambda item: item.created_at,
            reverse=True,
        ):
            if workload_type is not None and job.workload_type is not workload_type:
                continue
            if status is not None and job.status is not status:
                continue
            results.append(job)
            if len(results) >= limit:
                break
        return results


class InMemoryBudgetLedgerRepository(BudgetLedgerRepositoryPort):
    def __init__(
        self,
        allocated_millicredits: int = 25000,
        max_millicredits_per_job: int = 1500,
    ) -> None:
        self._allocated = allocated_millicredits
        self._max_per_job = max_millicredits_per_job
        self._windows: Dict[str, BudgetLedgerWindow] = {}

    def get_or_create_active_window(self, now: datetime) -> BudgetLedgerWindow:
        for window in self._windows.values():
            if window.window_start <= now < window.window_end:
                return window
        window = BudgetLedgerWindow(
            window_id="spark-90d-test",
            window_start=now,
            window_end=now + timedelta(days=90),
            millicredits_allocated=self._allocated,
            millicredits_reserved=0,
            millicredits_spent=0,
            max_millicredits_per_job=self._max_per_job,
        )
        self._windows[window.window_id] = window
        return window

    def reserve_millicredits(
        self,
        window_id: str,
        millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        updated = self._windows[window_id].reserve(millicredits)
        self._windows[window_id] = updated
        return updated

    def commit_millicredits(
        self,
        window_id: str,
        reserved_millicredits: int,
        actual_spent_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        updated = self._windows[window_id].commit(
            reserved_millicredits=reserved_millicredits,
            actual_spent_millicredits=actual_spent_millicredits,
        )
        self._windows[window_id] = updated
        return updated

    def release_millicredits(
        self,
        window_id: str,
        reserved_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        updated = self._windows[window_id].release(reserved_millicredits)
        self._windows[window_id] = updated
        return updated

    def refund_millicredits(
        self,
        window_id: str,
        spent_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        updated = self._windows[window_id].refund(spent_millicredits)
        self._windows[window_id] = updated
        return updated


class InMemoryBackendHealthRepository(BackendHealthRepositoryPort):
    def __init__(self) -> None:
        self._records: Dict[str, BackendHealthRecord] = {}

    def upsert(self, record: BackendHealthRecord) -> None:
        self._records[record.backend_class_id] = record

    def list_all(self) -> List[BackendHealthRecord]:
        return [
            self._records[key]
            for key in sorted(self._records.keys())
        ]


class InMemoryFrozenAngleRepository(FrozenAngleRepositoryPort):
    def __init__(self) -> None:
        self._items: List[FrozenQaoaAngles] = []

    def save(self, angles: FrozenQaoaAngles) -> None:
        self._items.append(angles)

    def get_latest(
        self,
        workload_key: str,
        depth_p: int,
    ) -> Optional[FrozenQaoaAngles]:
        matches = [
            item
            for item in self._items
            if item.workload_key == workload_key and item.depth_p == depth_p
        ]
        if not matches:
            return None
        return matches[-1]


class InMemoryArtifactStore(ArtifactStorePort):
    def __init__(self) -> None:
        self.objects: Dict[str, str] = {}

    def put_text(self, key: str, content: str, content_type: str) -> str:
        self.objects[key] = content
        return f"s3://quantum/{key}"

    def get_text(self, key: str) -> str:
        return self.objects[key]

    def list_keys(self, prefix: str) -> List[str]:
        return sorted(key for key in self.objects if key.startswith(prefix))


class FakeLocalSimulator(LocalSimulatorPort):
    def __init__(self, num_qubits: int = 2) -> None:
        self._num_qubits = num_qubits

    def compile_entrypoint(
        self,
        entrypoint: str,
        version: OpenQasmVersion = OpenQasmVersion.V2_0,
    ) -> CompiledCircuitBundle:
        return CompiledCircuitBundle(
            qs_sha256="a" * 64,
            qir_ll="; qir",
            qasm="OPENQASM 2.0;\n",
            qasm_version=version,
            num_qubits=self._num_qubits,
            num_results=self._num_qubits,
            gate_count=4,
        )

    def simulate_entrypoint(
        self,
        entrypoint: str,
        shots: int,
    ) -> LocalSimulationResult:
        half = shots // 2
        bitstrings = tuple(["00"] * half + ["11"] * (shots - half))
        return LocalSimulationResult(
            counts={"00": half, "11": shots - half},
            raw_bitstrings=bitstrings,
            duration_seconds=0.012,
        )

    def estimate_resources(
        self,
        entrypoint: str,
    ) -> FaultTolerantResourceEstimate:
        return FaultTolerantResourceEstimate(
            logical_qubits=8,
            physical_qubits=50000,
            t_count=100,
            ccz_count=20,
            rotation_count=0,
            measurement_count=3,
            runtime_nanoseconds=1000000,
            rqops=500000,
        )


class FakeQpuClient(QpuClientPort):
    def __init__(
        self,
        quoted_millicredits: int = 1000,
        fail_quote: bool = False,
        submit_timeout: bool = False,
        fail_submit: bool = False,
    ) -> None:
        self.quoted_millicredits = quoted_millicredits
        self.fail_quote = fail_quote
        self.submit_timeout = submit_timeout
        self.fail_submit = fail_submit
        self.submit_calls = 0
        self.remote_jobs: Dict[str, QpuJobLookup] = {}
        self.lookup_unavailable = False

    def prepare_and_quote(
        self,
        job_name: str,
        backend_class_id: str,
        qasm: str,
        shots: int,
    ) -> QpuQuote:
        if self.fail_quote:
            raise QpuUnavailableError("Backend quote endpoint offline")
        return QpuQuote(
            preparation_id="prep-001",
            execution_plan_id="plan-public",
            queue_priority_id="prio-standard",
            plan_name="Public Plan",
            priority_name="Standard Queue",
            quoted_millicredits=self.quoted_millicredits,
        )

    def submit_prepared(self, quote: QpuQuote) -> QpuSubmissionReceipt:
        self.submit_calls += 1
        if self.submit_timeout:
            raise SubmitUnknownError("Read timed out waiting for create_job response")
        if self.fail_submit:
            raise QpuUnavailableError("Open Quantum rejected job creation")
        return QpuSubmissionReceipt(
            openquantum_job_id="oq-job-123",
            status="Queued",
        )

    def wait_for_completion(
        self,
        openquantum_job_id: str,
        timeout_seconds: int = 600,
    ) -> QpuJobLookup:
        if self.lookup_unavailable:
            raise QpuUnavailableError("Open Quantum wait_for_completion unavailable")
        for lookup in self.remote_jobs.values():
            if lookup.openquantum_job_id == openquantum_job_id:
                return lookup
        return QpuJobLookup(
            openquantum_job_id=openquantum_job_id,
            name=openquantum_job_id,
            status="Completed",
            counts={"00": 128, "11": 128},
            calibration_json='{"backend":"fake"}',
        )

    def get_job_status(self, openquantum_job_id: str) -> QpuJobLookup:
        if self.lookup_unavailable:
            raise QpuUnavailableError("Open Quantum get_job unavailable")
        for lookup in self.remote_jobs.values():
            if lookup.openquantum_job_id == openquantum_job_id:
                return lookup
        return QpuJobLookup(
            openquantum_job_id=openquantum_job_id,
            name=openquantum_job_id,
            status="Running",
            counts=None,
            calibration_json=None,
        )

    def find_submitted_job_by_name(self, job_name: str) -> Optional[QpuJobLookup]:
        if self.lookup_unavailable:
            raise QpuUnavailableError("Open Quantum list_jobs unavailable")
        return self.remote_jobs.get(job_name)


class FakeMetricsSink(MetricsSinkPort):
    def __init__(self) -> None:
        self.outcomes: List[JobOutcome] = []
        self.sim_durations: List[float] = []
        self.last_window: Optional[BudgetLedgerWindow] = None
        self.last_health: Optional[BackendHealthRecord] = None

    def record_job_outcome(
        self,
        workload_type: WorkloadType,
        execution_target: ExecutionTarget,
        backend_class_id: str,
        outcome: JobOutcome,
    ) -> None:
        self.outcomes.append(outcome)

    def record_local_sim_duration(
        self,
        workload_type: WorkloadType,
        duration_seconds: float,
    ) -> None:
        self.sim_durations.append(duration_seconds)

    def record_budget_window(self, window: BudgetLedgerWindow) -> None:
        self.last_window = window

    def record_backend_health(self, record: BackendHealthRecord) -> None:
        self.last_health = record
