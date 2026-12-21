from datetime import datetime, timezone
from pathlib import Path

import grpc

from application.ports.shadow_feed import ShadowFeedPort
from domain.errors import ShadowFeedUnavailableError
from domain.matching_dispatch import AnonymizedCourierNode, AnonymizedOrderNode
from domain.shadow_feed import MatchingShadowSnapshot, WarehouseShadowSnapshot
from domain.warehouse_wave import FulfillmentTaskNode
from infrastructure.grpc.generated.fleet.v1 import fleet_pb2, fleet_pb2_grpc
from infrastructure.grpc.generated.fulfillment.v1 import task_pb2, task_pb2_grpc

_RPC_TIMEOUT_SECONDS = 5.0


class GrpcShadowFeedClient(ShadowFeedPort):
    def __init__(
        self,
        warehouse_grpc_url: str,
        matching_grpc_url: str,
        pki_dir: Path,
        timeout_seconds: float = _RPC_TIMEOUT_SECONDS,
    ) -> None:
        self._warehouse_grpc_url = warehouse_grpc_url
        self._matching_grpc_url = matching_grpc_url
        self._pki_dir = pki_dir
        self._timeout_seconds = timeout_seconds

    def fetch_warehouse_wave_snapshot(
        self,
        max_tasks: int,
    ) -> WarehouseShadowSnapshot:
        credentials = self._channel_credentials()
        try:
            with grpc.secure_channel(self._warehouse_grpc_url, credentials) as channel:
                stub = task_pb2_grpc.FulfillmentTaskServiceStub(channel)
                response = stub.GetWaveSnapshot(
                    task_pb2.GetWaveSnapshotRequest(max_tasks=max_tasks),
                    timeout=self._timeout_seconds,
                )
        except grpc.RpcError as exc:
            raise ShadowFeedUnavailableError(
                f"Warehouse shadow feed failed ({exc.code().name}): {exc.details()}"
            ) from exc

        captured = self._timestamp_to_utc(response.captured_at.seconds, response.captured_at.nanos)
        nodes = [
            FulfillmentTaskNode(
                task_index=int(item.task_index),
                zone_id=int(item.zone_id),
                urgency_bias=float(item.urgency_bias),
            )
            for item in response.tasks
        ]
        return WarehouseShadowSnapshot.build(
            tasks=nodes,
            total_pending_tasks=int(response.total_pending_tasks),
            captured_at=captured,
        )

    def fetch_matching_dispatch_snapshot(
        self,
        max_orders: int,
        max_couriers: int,
        max_qubits: int,
    ) -> MatchingShadowSnapshot:
        credentials = self._channel_credentials()
        try:
            with grpc.secure_channel(self._matching_grpc_url, credentials) as channel:
                stub = fleet_pb2_grpc.CourierTelemetryServiceStub(channel)
                response = stub.GetDispatchShadowSnapshot(
                    fleet_pb2.GetDispatchShadowSnapshotRequest(
                        max_orders=max_orders,
                        max_couriers=max_couriers,
                    ),
                    timeout=self._timeout_seconds,
                )
        except grpc.RpcError as exc:
            raise ShadowFeedUnavailableError(
                f"Matching shadow feed failed ({exc.code().name}): {exc.details()}"
            ) from exc

        captured = self._timestamp_to_utc(response.captured_at.seconds, response.captured_at.nanos)
        orders = [
            AnonymizedOrderNode(
                order_index=int(item.order_index),
                weight_kg=float(item.weight_kg),
                pickup_lat=float(item.pickup_lat),
                pickup_lon=float(item.pickup_lon),
            )
            for item in response.orders
        ]
        couriers = [
            AnonymizedCourierNode(
                courier_index=int(item.courier_index),
                capacity_kg=float(item.capacity_kg),
                current_lat=float(item.current_lat),
                current_lon=float(item.current_lon),
            )
            for item in response.couriers
        ]
        return MatchingShadowSnapshot.build(
            orders=orders,
            couriers=couriers,
            total_pending_orders=int(response.total_pending_orders),
            total_online_couriers=int(response.total_online_couriers),
            captured_at=captured,
            max_qubits=max_qubits,
        )

    def _channel_credentials(self) -> grpc.ChannelCredentials:
        ca_pem = (self._pki_dir / "ca.pem").read_bytes()
        cert_pem = (self._pki_dir / "tls.crt").read_bytes()
        key_pem = (self._pki_dir / "tls.key").read_bytes()
        return grpc.ssl_channel_credentials(
            root_certificates=ca_pem,
            private_key=key_pem,
            certificate_chain=cert_pem,
        )

    @staticmethod
    def _timestamp_to_utc(seconds: int, nanos: int) -> datetime:
        if seconds <= 0:
            return datetime.now(timezone.utc)
        return datetime.fromtimestamp(seconds + (nanos / 1_000_000_000.0), tz=timezone.utc)
