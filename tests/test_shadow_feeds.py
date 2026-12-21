import json
from concurrent import futures
from datetime import datetime, timezone
from http import HTTPStatus
from pathlib import Path
from typing import Iterator, Optional

import grpc
import pytest
from google.protobuf.timestamp_pb2 import Timestamp

from application.capture_shadow_snapshot_use_case import (
    CaptureMatchingShadowUseCase,
    CaptureWarehouseShadowUseCase,
)
from application.ports.shadow_feed import ShadowFeedPort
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
from domain.errors import ShadowFeedUnavailableError
from domain.matching_dispatch import (
    AnonymizedCourierNode,
    AnonymizedOrderNode,
    MatchingDispatchProblem,
)
from domain.shadow_feed import MatchingShadowSnapshot, WarehouseShadowSnapshot
from domain.warehouse_wave import FulfillmentTaskNode, WarehouseWaveProblem
from infrastructure.grpc.generated.fleet.v1 import fleet_pb2, fleet_pb2_grpc
from infrastructure.grpc.generated.fulfillment.v1 import task_pb2, task_pb2_grpc
from infrastructure.grpc.shadow_feed_client import GrpcShadowFeedClient
from infrastructure.http.quantum_http_api import QuantumHttpRouter
from tests.fakes import (
    FakeClock,
    FakeLocalSimulator,
    FakeMetricsSink,
    FakeQpuClient,
    InMemoryArtifactStore,
    InMemoryBackendHealthRepository,
    InMemoryBudgetLedgerRepository,
    InMemoryJobRepository,
)

_PKI_ROOT = Path("tests/fixtures/pki")


class _FakeShadowFeed(ShadowFeedPort):
    def __init__(
        self,
        warehouse_snapshot: Optional[WarehouseShadowSnapshot] = None,
        matching_snapshot: Optional[MatchingShadowSnapshot] = None,
        fail_with: Optional[str] = None,
    ) -> None:
        self._warehouse = warehouse_snapshot
        self._matching = matching_snapshot
        self._fail_with = fail_with
        self.last_max_tasks: int = 0
        self.last_max_orders: int = 0
        self.last_max_couriers: int = 0

    def fetch_warehouse_wave_snapshot(
        self,
        max_tasks: int,
    ) -> WarehouseShadowSnapshot:
        self.last_max_tasks = max_tasks
        if self._fail_with is not None:
            raise ShadowFeedUnavailableError(self._fail_with)
        assert self._warehouse is not None
        return self._warehouse

    def fetch_matching_dispatch_snapshot(
        self,
        max_orders: int,
        max_couriers: int,
        max_qubits: int,
    ) -> MatchingShadowSnapshot:
        self.last_max_orders = max_orders
        self.last_max_couriers = max_couriers
        if self._fail_with is not None:
            raise ShadowFeedUnavailableError(self._fail_with)
        assert self._matching is not None
        return self._matching


def _build_router(shadow_feed: ShadowFeedPort) -> QuantumHttpRouter:
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository()
    artifact_store = InMemoryArtifactStore()
    local_sim = FakeLocalSimulator()
    qpu = FakeQpuClient()
    clock = FakeClock()
    metrics = FakeMetricsSink()
    health_repo = InMemoryBackendHealthRepository()
    return QuantumHttpRouter(
        submit_job=SubmitQuantumJobUseCase(
            job_repo=job_repo,
            budget_repo=budget_repo,
            artifact_store=artifact_store,
            local_simulator=local_sim,
            qpu_client=qpu,
            clock=clock,
            metrics=metrics,
            max_local_sim_qubits=16,
            health_repo=health_repo,
        ),
        get_job=GetQuantumJobUseCase(job_repo),
        list_jobs=ListQuantumJobsUseCase(job_repo),
        get_budget=GetBudgetSummaryUseCase(budget_repo, clock),
        list_health=ListBackendHealthUseCase(health_repo),
        reconcile_unknown=ReconcileUnknownSubmissionsUseCase(
            job_repo=job_repo,
            budget_repo=budget_repo,
            artifact_store=artifact_store,
            qpu_client=qpu,
            clock=clock,
            metrics=metrics,
            health_repo=health_repo,
        ),
        get_artifact=GetQuantumArtifactUseCase(job_repo, artifact_store),
        preview_quote=PreviewQuantumQuoteUseCase(
            budget_repo=budget_repo,
            local_simulator=local_sim,
            qpu_client=qpu,
            clock=clock,
            max_local_sim_qubits=16,
        ),
        capture_warehouse_shadow=CaptureWarehouseShadowUseCase(shadow_feed, 16),
        capture_matching_shadow=CaptureMatchingShadowUseCase(shadow_feed, 16),
    )


def test_warehouse_shadow_snapshot_builds_valid_qaoa_payload_or_reports_insufficient() -> None:
    now = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
    sufficient = WarehouseShadowSnapshot.build(
        tasks=[
            FulfillmentTaskNode(task_index=0, zone_id=0, urgency_bias=0.9),
            FulfillmentTaskNode(task_index=1, zone_id=1, urgency_bias=0.4),
            FulfillmentTaskNode(task_index=2, zone_id=0, urgency_bias=0.2),
        ],
        total_pending_tasks=7,
        captured_at=now,
    )
    assert sufficient.sufficient_for_qaoa is True
    assert sufficient.payload is not None
    problem = WarehouseWaveProblem.from_payload_json(json.dumps(sufficient.payload))
    assert len(problem.tasks) == 3

    insufficient = WarehouseShadowSnapshot.build(
        tasks=[FulfillmentTaskNode(task_index=0, zone_id=0, urgency_bias=0.5)],
        total_pending_tasks=1,
        captured_at=now,
    )
    assert insufficient.sufficient_for_qaoa is False
    assert insufficient.payload is None
    assert "at least 2" in insufficient.reason


def test_matching_shadow_snapshot_trims_orders_to_couriers_and_validates_payload() -> None:
    now = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
    snapshot = MatchingShadowSnapshot.build(
        orders=[
            AnonymizedOrderNode(0, 3.0, -6.175, 106.827),
            AnonymizedOrderNode(1, 5.0, -6.208, 106.846),
            AnonymizedOrderNode(2, 2.0, -6.220, 106.851),
        ],
        couriers=[
            AnonymizedCourierNode(0, 15.0, -6.176, 106.828),
            AnonymizedCourierNode(1, 20.0, -6.209, 106.845),
        ],
        total_pending_orders=3,
        total_online_couriers=2,
        captured_at=now,
        max_qubits=16,
    )
    assert snapshot.sufficient_for_qaoa is True
    assert len(snapshot.orders) == 2
    assert len(snapshot.couriers) == 2
    assert snapshot.payload is not None
    problem = MatchingDispatchProblem.from_payload_json(json.dumps(snapshot.payload))
    assert problem.num_qubits == 4


def test_http_router_serves_shadow_endpoints_and_handles_errors() -> None:
    now = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
    wh = WarehouseShadowSnapshot.build(
        tasks=[
            FulfillmentTaskNode(0, 0, 0.8),
            FulfillmentTaskNode(1, 1, 0.3),
        ],
        total_pending_tasks=2,
        captured_at=now,
    )
    mt = MatchingShadowSnapshot.build(
        orders=[],
        couriers=[],
        total_pending_orders=0,
        total_online_couriers=0,
        captured_at=now,
        max_qubits=16,
    )
    fake = _FakeShadowFeed(warehouse_snapshot=wh, matching_snapshot=mt)
    router = _build_router(fake)

    wh_resp = router.handle_get("/api/v1/quantum/shadow/warehouse", "maxTasks=8")
    assert wh_resp is not None
    assert wh_resp.status == HTTPStatus.OK
    assert fake.last_max_tasks == 8
    wh_body = json.loads(wh_resp.body.decode("utf-8"))
    assert wh_body["sufficientForQaoa"] is True
    assert wh_body["capturedTasksCount"] == 2
    assert wh_body["totalPendingTasks"] == 2

    bad_wh = router.handle_get("/api/v1/quantum/shadow/warehouse", "maxTasks=99")
    assert bad_wh is not None
    assert bad_wh.status == HTTPStatus.BAD_REQUEST

    mt_resp = router.handle_get("/api/v1/quantum/shadow/matching", "maxOrders=3&maxCouriers=3")
    assert mt_resp is not None
    assert mt_resp.status == HTTPStatus.OK
    mt_body = json.loads(mt_resp.body.decode("utf-8"))
    assert mt_body["sufficientForQaoa"] is False
    assert mt_body["payload"] is None

    failing_router = _build_router(_FakeShadowFeed(fail_with="upstream down"))
    down_resp = failing_router.handle_get("/api/v1/quantum/shadow/warehouse", "")
    assert down_resp is not None
    assert down_resp.status == HTTPStatus.BAD_GATEWAY


class _TestWarehouseServicer(task_pb2_grpc.FulfillmentTaskServiceServicer):
    def CreateFulfillmentTask(
        self,
        request: task_pb2.CreateFulfillmentTaskRequest,
        context: grpc.ServicerContext,
    ) -> task_pb2.CreateFulfillmentTaskResponse:
        raise NotImplementedError("unused in shadow test")

    def CancelFulfillmentTask(
        self,
        request: task_pb2.CancelFulfillmentTaskRequest,
        context: grpc.ServicerContext,
    ) -> task_pb2.CancelFulfillmentTaskResponse:
        raise NotImplementedError("unused in shadow test")

    def RecordCourierAwb(
        self,
        request: task_pb2.RecordCourierAwbRequest,
        context: grpc.ServicerContext,
    ) -> task_pb2.RecordCourierAwbResponse:
        raise NotImplementedError("unused in shadow test")

    def GetWaveSnapshot(
        self,
        request: task_pb2.GetWaveSnapshotRequest,
        context: grpc.ServicerContext,
    ) -> task_pb2.GetWaveSnapshotResponse:
        return task_pb2.GetWaveSnapshotResponse(
            tasks=[
                task_pb2.AnonymizedWaveTask(task_index=0, zone_id=0, urgency_bias=0.95),
                task_pb2.AnonymizedWaveTask(task_index=1, zone_id=2, urgency_bias=0.25),
            ],
            total_pending_tasks=5,
            captured_at=Timestamp(seconds=1_766_311_200, nanos=0),
        )


class _TestMatchingServicer(fleet_pb2_grpc.CourierTelemetryServiceServicer):
    def DispatchCourier(
        self,
        request: fleet_pb2.DispatchCourierRequest,
        context: grpc.ServicerContext,
    ) -> fleet_pb2.DispatchCourierResponse:
        raise NotImplementedError("unused in shadow test")

    def StreamDriverLocation(
        self,
        request_iterator: Iterator[fleet_pb2.DriverLocationPing],
        context: grpc.ServicerContext,
    ) -> Iterator[fleet_pb2.DriverLocationAck]:
        raise NotImplementedError("unused in shadow test")

    def GetDispatchShadowSnapshot(
        self,
        request: fleet_pb2.GetDispatchShadowSnapshotRequest,
        context: grpc.ServicerContext,
    ) -> fleet_pb2.GetDispatchShadowSnapshotResponse:
        return fleet_pb2.GetDispatchShadowSnapshotResponse(
            orders=[
                fleet_pb2.AnonymizedDispatchOrder(
                    order_index=0,
                    weight_kg=4.0,
                    pickup_lat=-6.175,
                    pickup_lon=106.827,
                ),
                fleet_pb2.AnonymizedDispatchOrder(
                    order_index=1,
                    weight_kg=6.0,
                    pickup_lat=-6.209,
                    pickup_lon=106.846,
                ),
            ],
            couriers=[
                fleet_pb2.AnonymizedDispatchCourier(
                    courier_index=0,
                    capacity_kg=15.0,
                    current_lat=-6.176,
                    current_lon=106.828,
                ),
                fleet_pb2.AnonymizedDispatchCourier(
                    courier_index=1,
                    capacity_kg=20.0,
                    current_lat=-6.210,
                    current_lon=106.845,
                ),
            ],
            total_pending_orders=2,
            total_online_couriers=2,
            captured_at=Timestamp(seconds=1_766_311_200, nanos=0),
        )


def test_grpc_shadow_feed_client_mtls_round_trip() -> None:
    server_dir = _PKI_ROOT / "quantum"
    if not (server_dir / "ca.pem").is_file():
        pytest.skip("test PKI fixtures not generated")

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    task_pb2_grpc.add_FulfillmentTaskServiceServicer_to_server(
        _TestWarehouseServicer(),
        server,
    )
    fleet_pb2_grpc.add_CourierTelemetryServiceServicer_to_server(
        _TestMatchingServicer(),
        server,
    )
    creds = grpc.ssl_server_credentials(
        private_key_certificate_chain_pairs=[
            ((server_dir / "tls.key").read_bytes(), (server_dir / "tls.crt").read_bytes())
        ],
        root_certificates=(server_dir / "ca.pem").read_bytes(),
        require_client_auth=True,
    )
    port = server.add_secure_port("127.0.0.1:0", creds)
    server.start()
    try:
        client = GrpcShadowFeedClient(
            warehouse_grpc_url=f"localhost:{port}",
            matching_grpc_url=f"localhost:{port}",
            pki_dir=server_dir,
        )
        wh = client.fetch_warehouse_wave_snapshot(max_tasks=6)
        assert wh.sufficient_for_qaoa is True
        assert wh.total_pending_tasks == 5
        assert len(wh.tasks) == 2

        mt = client.fetch_matching_dispatch_snapshot(
            max_orders=3,
            max_couriers=3,
            max_qubits=16,
        )
        assert mt.sufficient_for_qaoa is True
        assert mt.total_online_couriers == 2
        assert len(mt.orders) == 2
        assert len(mt.couriers) == 2
    finally:
        server.stop(grace=1.0).wait()
