from concurrent import futures
from pathlib import Path
from typing import List, Optional, Tuple

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from domain.spiffe_policy import SpiffeAllowList
from infrastructure.grpc.generated.quantum.v1 import quantum_pb2_grpc
from infrastructure.grpc.metrics_interceptor import GrpcMetricsInterceptor
from infrastructure.grpc.quantum_servicer import QuantumGrpcServicer
from infrastructure.observability.prometheus_metrics import PrometheusMetricsSink
from infrastructure.security.spiffe_interceptor import (
    SpiffePeerAuthorizationInterceptor,
)


class QuantumGrpcServer:
    def __init__(
        self,
        host: str,
        port: int,
        pki_dir: Path,
        allow_list: SpiffeAllowList,
        servicer: QuantumGrpcServicer,
        max_workers: int = 8,
        metrics_sink: Optional[PrometheusMetricsSink] = None,
    ) -> None:
        interceptors: List[grpc.ServerInterceptor[object, object]] = []
        if metrics_sink is not None:
            interceptors.append(GrpcMetricsInterceptor(metrics_sink))
        interceptors.append(SpiffePeerAuthorizationInterceptor(allow_list))
        self._server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=max_workers),
            interceptors=interceptors,
        )
        quantum_pb2_grpc.add_QuantumServiceServicer_to_server(
            servicer,
            self._server,
        )
        health_servicer = health.HealthServicer()
        health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
        health_servicer.set(
            "quantum.v1.QuantumService",
            health_pb2.HealthCheckResponse.SERVING,
        )
        health_pb2_grpc.add_HealthServicer_to_server(health_servicer, self._server)

        ca_pem = (pki_dir / "ca.pem").read_bytes()
        cert_pem = (pki_dir / "tls.crt").read_bytes()
        key_pem = (pki_dir / "tls.key").read_bytes()

        credentials = grpc.ssl_server_credentials(
            private_key_certificate_chain_pairs=[(key_pem, cert_pem)],
            root_certificates=ca_pem,
            require_client_auth=True,
        )
        self._bound_port = int(
            self._server.add_secure_port(f"{host}:{port}", credentials)
        )
        if self._bound_port <= 0:
            raise RuntimeError(f"Failed to bind mTLS gRPC server on {host}:{port}")
        self._host = host

    @property
    def bound_address(self) -> Tuple[str, int]:
        return self._host, self._bound_port

    def start(self) -> None:
        self._server.start()

    def stop(self, grace_seconds: int) -> None:
        self._server.stop(grace=float(grace_seconds)).wait()
