from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from application.ports.metrics_sink import MetricsSinkPort
from domain.backend_health import BackendHealthRecord
from domain.budget_ledger import BudgetLedgerWindow
from domain.enums import ExecutionTarget, JobOutcome, WorkloadType


class PrometheusMetricsSink(MetricsSinkPort):
    def __init__(self, service_version: str) -> None:
        self._registry = CollectorRegistry()
        self._build_info = Gauge(
            "kinetix_build_info",
            "Kinetix service build information",
            ["service", "version"],
            registry=self._registry,
        )
        self._build_info.labels(
            service="quantum",
            version=service_version,
        ).set(1.0)
        self._jobs_total = Counter(
            "quantum_jobs_total",
            "Total quantum jobs processed by workload, target, backend, and outcome",
            ["workload", "target", "backend", "outcome"],
            registry=self._registry,
        )
        self._local_sim_duration = Histogram(
            "quantum_local_sim_duration_seconds",
            "Duration of local Q# simulations in seconds",
            ["workload"],
            registry=self._registry,
        )
        self._budget_millicredits = Gauge(
            "quantum_budget_millicredits",
            "Current Spark budget millicredits by state",
            ["window_id", "state"],
            registry=self._registry,
        )
        self._backend_chsh_s = Gauge(
            "quantum_backend_chsh_s",
            "Latest empirical CHSH |S| statistic per quantum backend",
            ["backend"],
            registry=self._registry,
        )
        self._backend_bell_fidelity = Gauge(
            "quantum_backend_bell_fidelity",
            "Latest empirical Bell state fidelity per quantum backend",
            ["backend"],
            registry=self._registry,
        )

    def record_job_outcome(
        self,
        workload_type: WorkloadType,
        execution_target: ExecutionTarget,
        backend_class_id: str,
        outcome: JobOutcome,
    ) -> None:
        self._jobs_total.labels(
            workload=workload_type.value,
            target=execution_target.value,
            backend=backend_class_id,
            outcome=outcome.value,
        ).inc()

    def record_local_sim_duration(
        self,
        workload_type: WorkloadType,
        duration_seconds: float,
    ) -> None:
        self._local_sim_duration.labels(workload=workload_type.value).observe(
            duration_seconds
        )

    def record_budget_window(self, window: BudgetLedgerWindow) -> None:
        self._budget_millicredits.labels(
            window_id=window.window_id,
            state="allocated",
        ).set(float(window.millicredits_allocated))
        self._budget_millicredits.labels(
            window_id=window.window_id,
            state="reserved",
        ).set(float(window.millicredits_reserved))
        self._budget_millicredits.labels(
            window_id=window.window_id,
            state="spent",
        ).set(float(window.millicredits_spent))
        self._budget_millicredits.labels(
            window_id=window.window_id,
            state="remaining",
        ).set(float(window.millicredits_remaining))

    def record_backend_health(self, record: BackendHealthRecord) -> None:
        if record.latest_chsh_s is not None:
            self._backend_chsh_s.labels(backend=record.backend_class_id).set(
                record.latest_chsh_s
            )
        if record.latest_bell_fidelity is not None:
            self._backend_bell_fidelity.labels(backend=record.backend_class_id).set(
                record.latest_bell_fidelity
            )

    def render_latest(self) -> bytes:
        return bytes(generate_latest(self._registry))
