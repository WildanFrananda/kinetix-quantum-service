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
            service="kinetix-quantum-service",
            version=service_version,
        ).set(1.0)
        self._http_requests_total = Counter(
            "kinetix_http_requests_total",
            "HTTP requests answered, by method, route template, and status",
            ["method", "route", "status"],
            registry=self._registry,
        )
        self._http_requests_total.labels(method="GET", route="/health", status="200")
        self._http_request_duration_seconds = Histogram(
            "kinetix_http_request_duration_seconds",
            "Time to answer an HTTP request, by method and route template",
            ["method", "route"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
            registry=self._registry,
        )
        self._http_request_duration_seconds.labels(method="GET", route="/health")
        self._grpc_server_calls_total = Counter(
            "kinetix_grpc_server_calls_total",
            "gRPC server RPC calls answered, by method and status code",
            ["method", "grpc_code"],
            registry=self._registry,
        )
        self._grpc_server_calls_total.labels(
            method="/grpc.health.v1.Health/Check",
            grpc_code="OK",
        )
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

    def record_http_request(
        self,
        method: str,
        route: str,
        status: int,
        duration_seconds: float,
    ) -> None:
        self._http_requests_total.labels(
            method=method,
            route=route,
            status=str(status),
        ).inc()
        self._http_request_duration_seconds.labels(
            method=method,
            route=route,
        ).observe(max(0.0, duration_seconds))

    def record_grpc_server_call(self, method: str, grpc_code: str) -> None:
        self._grpc_server_calls_total.labels(
            method=method,
            grpc_code=grpc_code,
        ).inc()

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
