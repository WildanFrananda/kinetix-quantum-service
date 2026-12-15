import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Tuple

from infrastructure.observability.prometheus_metrics import PrometheusMetricsSink


class OpsHttpServer:
    def __init__(
        self,
        host: str,
        port: int,
        service_version: str,
        readiness_check: Callable[[], bool],
        metrics_sink: PrometheusMetricsSink,
    ) -> None:
        self._service_version = service_version
        self._readiness_check = readiness_check
        self._metrics_sink = metrics_sink
        self._server = ThreadingHTTPServer(
            (host, port),
            self._build_handler_class(),
        )
        self._thread: threading.Thread = threading.Thread(
            target=self._server.serve_forever,
            name="quantum-ops-http",
            daemon=True,
        )

    @property
    def bound_address(self) -> Tuple[str, int]:
        addr = self._server.server_address
        return str(addr[0]), int(addr[1])

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def _build_handler_class(self) -> type[BaseHTTPRequestHandler]:
        service_version = self._service_version
        readiness_check = self._readiness_check
        metrics_sink = self._metrics_sink

        class _OpsRequestHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/health":
                    payload = json.dumps(
                        {
                            "status": "ok",
                            "service": "kinetix-quantum-service",
                            "version": service_version,
                        }
                    ).encode("utf-8")
                    self._send_bytes(
                        HTTPStatus.OK,
                        "application/json",
                        payload,
                    )
                    return

                if self.path == "/health/ready":
                    ready = readiness_check()
                    status = (
                        HTTPStatus.OK
                        if ready
                        else HTTPStatus.SERVICE_UNAVAILABLE
                    )
                    payload = json.dumps(
                        {
                            "status": "ready" if ready else "not_ready",
                            "service": "kinetix-quantum-service",
                            "version": service_version,
                        }
                    ).encode("utf-8")
                    self._send_bytes(status, "application/json", payload)
                    return

                if self.path == "/metrics":
                    payload = metrics_sink.render_latest()
                    self._send_bytes(
                        HTTPStatus.OK,
                        "text/plain; version=0.0.4; charset=utf-8",
                        payload,
                    )
                    return

                self._send_bytes(
                    HTTPStatus.NOT_FOUND,
                    "application/json",
                    b'{"error":"not_found"}',
                )

            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_bytes(
                self,
                status: HTTPStatus,
                content_type: str,
                body: bytes,
            ) -> None:
                self.send_response(int(status))
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return _OpsRequestHandler
