import logging
import signal
import threading
from pathlib import Path
from types import FrameType
from typing import Optional

from application.capture_shadow_snapshot_use_case import (
    CaptureMatchingShadowUseCase,
    CaptureWarehouseShadowUseCase,
)
from application.preview_quote_use_case import PreviewQuantumQuoteUseCase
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
from application.submit_job_use_case import SubmitQuantumJobUseCase
from infrastructure.clock.utc_clock import UtcClock
from infrastructure.compiler.qdk_adapter import QdkLocalSimulatorAdapter
from infrastructure.compiler.qir_transpiler import QirBaseToOpenQasmTranspiler
from infrastructure.compiler.scipy_qaoa_optimizer import ScipyQaoaWarmStartOptimizer
from infrastructure.config.settings import QuantumServiceConfig
from infrastructure.grpc.grpc_server import QuantumGrpcServer
from infrastructure.grpc.quantum_servicer import QuantumGrpcServicer
from infrastructure.grpc.shadow_feed_client import GrpcShadowFeedClient
from infrastructure.http.ops_server import OpsHttpServer
from infrastructure.http.quantum_http_api import QuantumHttpRouter
from infrastructure.observability.prometheus_metrics import PrometheusMetricsSink
from infrastructure.persistence.database import PostgresDatabase
from infrastructure.persistence.postgres_backend_health_repository import (
    PostgresBackendHealthRepository,
)
from infrastructure.persistence.postgres_budget_ledger_repository import (
    PostgresBudgetLedgerRepository,
)
from infrastructure.persistence.postgres_frozen_angle_repository import (
    PostgresFrozenAngleRepository,
)
from infrastructure.persistence.postgres_job_repository import PostgresJobRepository
from infrastructure.qpu.openquantum_adapter import OpenQuantumQpuAdapter
from infrastructure.storage.versitygw_artifact_store import VersityGwArtifactStore

_LOGGER = logging.getLogger(__name__)


def run_service() -> int:
    config = QuantumServiceConfig.from_env()
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    db = PostgresDatabase(config.database_url)
    applied = db.apply_migrations(Path("migrations"))
    _LOGGER.info("Applied %d database migrations", applied)

    clock = UtcClock()
    metrics = PrometheusMetricsSink(service_version=config.service_version)
    job_repo = PostgresJobRepository(db)
    budget_repo = PostgresBudgetLedgerRepository(
        db=db,
        allocated_millicredits=config.window_allocated_millicredits,
        max_millicredits_per_job=config.max_millicredits_per_job,
    )
    health_repo = PostgresBackendHealthRepository(db)
    frozen_angle_repo = PostgresFrozenAngleRepository(db)
    qaoa_optimizer = ScipyQaoaWarmStartOptimizer()
    metrics.record_budget_window(budget_repo.get_or_create_active_window(clock.now()))

    artifact_store = VersityGwArtifactStore(
        endpoint_url=config.object_store_endpoint,
        bucket=config.object_store_bucket,
        region=config.object_store_region,
        access_key=config.object_store_access_key,
        secret_key=config.object_store_secret_key,
    )
    local_sim = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )
    qpu_client = OpenQuantumQpuAdapter(
        client_id=config.openquantum_client_id,
        client_secret=config.openquantum_client_secret,
        job_subcategory_id=config.openquantum_job_subcategory_id,
    )

    submit_job = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifact_store,
        local_simulator=local_sim,
        qpu_client=qpu_client,
        clock=clock,
        metrics=metrics,
        max_local_sim_qubits=config.max_local_sim_qubits,
        health_repo=health_repo,
        frozen_angle_repo=frozen_angle_repo,
        qaoa_optimizer=qaoa_optimizer,
    )
    get_job = GetQuantumJobUseCase(job_repo)
    list_jobs = ListQuantumJobsUseCase(job_repo)
    get_budget = GetBudgetSummaryUseCase(budget_repo, clock)
    list_health = ListBackendHealthUseCase(health_repo)
    reconcile_unknown = ReconcileUnknownSubmissionsUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifact_store,
        qpu_client=qpu_client,
        clock=clock,
        metrics=metrics,
        health_repo=health_repo,
        frozen_angle_repo=frozen_angle_repo,
    )
    get_artifact = GetQuantumArtifactUseCase(job_repo, artifact_store)
    preview_quote = PreviewQuantumQuoteUseCase(
        budget_repo=budget_repo,
        local_simulator=local_sim,
        qpu_client=qpu_client,
        clock=clock,
        max_local_sim_qubits=config.max_local_sim_qubits,
    )
    shadow_feed_client = GrpcShadowFeedClient(
        warehouse_grpc_url=config.warehouse_grpc_url,
        matching_grpc_url=config.matching_grpc_url,
        pki_dir=config.pki_dir,
    )
    capture_warehouse_shadow = CaptureWarehouseShadowUseCase(
        shadow_feed=shadow_feed_client,
        max_local_sim_qubits=config.max_local_sim_qubits,
    )
    capture_matching_shadow = CaptureMatchingShadowUseCase(
        shadow_feed=shadow_feed_client,
        max_local_sim_qubits=config.max_local_sim_qubits,
    )

    servicer = QuantumGrpcServicer(
        submit_job=submit_job,
        get_job=get_job,
        list_jobs=list_jobs,
        get_budget=get_budget,
        list_health=list_health,
        reconcile_unknown=reconcile_unknown,
    )

    api_router = QuantumHttpRouter(
        submit_job=submit_job,
        get_job=get_job,
        list_jobs=list_jobs,
        get_budget=get_budget,
        list_health=list_health,
        reconcile_unknown=reconcile_unknown,
        get_artifact=get_artifact,
        preview_quote=preview_quote,
        capture_warehouse_shadow=capture_warehouse_shadow,
        capture_matching_shadow=capture_matching_shadow,
    )

    grpc_server = QuantumGrpcServer(
        host=config.grpc_host,
        port=config.grpc_port,
        pki_dir=config.pki_dir,
        allow_list=config.spiffe_allow_list,
        servicer=servicer,
        metrics_sink=metrics,
    )
    ops_server = OpsHttpServer(
        host=config.http_host,
        port=config.http_port,
        service_version=config.service_version,
        readiness_check=db.ping,
        metrics_sink=metrics,
        api_router=api_router,
    )

    stop_event = threading.Event()

    def _handle_signal(signum: int, frame: Optional[FrameType]) -> None:
        _LOGGER.info("Received signal %d, starting graceful shutdown", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    grpc_server.start()
    ops_server.start()
    _LOGGER.info(
        "kinetix-quantum-service started (gRPC=%s:%d, HTTP=%s:%d)",
        config.grpc_host,
        config.grpc_port,
        config.http_host,
        config.http_port,
    )

    stop_event.wait()
    ops_server.stop()
    grpc_server.stop(config.shutdown_grace_seconds)
    _LOGGER.info("kinetix-quantum-service stopped cleanly")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_service())
