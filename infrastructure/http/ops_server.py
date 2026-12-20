import json
import logging
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional, Tuple
from urllib.parse import urlsplit

from infrastructure.http.quantum_http_api import HttpResponse, QuantumHttpRouter
from infrastructure.observability.prometheus_metrics import PrometheusMetricsSink

_MAX_BODY_BYTES = 1_048_576
_LOGGER = logging.getLogger(__name__)


class OpsHttpServer:
    def __init__(
        self,
        host: str,
        port: int,
        service_version: str,
        readiness_check: Callable[[], bool],
        metrics_sink: PrometheusMetricsSink,
        api_router: Optional[QuantumHttpRouter] = None,
    ) -> None:
        self._service_version = service_version
        self._readiness_check = readiness_check
        self._metrics_sink = metrics_sink
        self._api_router = api_router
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
        api_router = self._api_router

        class _OpsRequestHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                started = time.monotonic()
                parsed = urlsplit(self.path)
                path = parsed.path

                if path == "/health":
                    payload = json.dumps(
                        {
                            "status": "ok",
                            "service": "kinetix-quantum-service",
                            "version": service_version,
                        }
                    ).encode("utf-8")
                    self._finish(
                        "GET",
                        HttpResponse(
                            status=HTTPStatus.OK,
                            content_type="application/json; charset=utf-8",
                            body=payload,
                            route_template="/health",
                        ),
                        started,
                    )
                    return

                if path == "/health/ready":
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
                    self._finish(
                        "GET",
                        HttpResponse(
                            status=status,
                            content_type="application/json; charset=utf-8",
                            body=payload,
                            route_template="/health/ready",
                        ),
                        started,
                    )
                    return

                if path == "/metrics":
                    payload = metrics_sink.render_latest()
                    self._finish(
                        "GET",
                        HttpResponse(
                            status=HTTPStatus.OK,
                            content_type="text/plain; version=0.0.4; charset=utf-8",
                            body=payload,
                            route_template="/metrics",
                        ),
                        started,
                    )
                    return

                if api_router is not None:
                    try:
                        response = api_router.handle_get(path, parsed.query)
                    except Exception:
                        _LOGGER.exception("Unhandled error serving GET %s", path)
                        self._finish(
                            "GET",
                            HttpResponse(
                                status=HTTPStatus.INTERNAL_SERVER_ERROR,
                                content_type="application/json; charset=utf-8",
                                body=b'{"error":"internal_error","message":"Internal server error"}',
                                route_template="/error",
                            ),
                            started,
                        )
                        return
                    if response is not None:
                        self._finish("GET", response, started)
                        return

                self._finish(
                    "GET",
                    HttpResponse(
                        status=HTTPStatus.NOT_FOUND,
                        content_type="application/json; charset=utf-8",
                        body=b'{"error":"not_found"}',
                        route_template="/unknown",
                    ),
                    started,
                )

            def do_POST(self) -> None:
                started = time.monotonic()
                parsed = urlsplit(self.path)
                path = parsed.path

                raw_length = self.headers.get("Content-Length", "0").strip()
                try:
                    content_length = int(raw_length)
                except ValueError:
                    self._finish(
                        "POST",
                        HttpResponse(
                            status=HTTPStatus.BAD_REQUEST,
                            content_type="application/json; charset=utf-8",
                            body=b'{"error":"invalid_content_length"}',
                            route_template="/unknown",
                        ),
                        started,
                    )
                    return

                if content_length < 0 or content_length > _MAX_BODY_BYTES:
                    self._finish(
                        "POST",
                        HttpResponse(
                            status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                            content_type="application/json; charset=utf-8",
                            body=b'{"error":"payload_too_large"}',
                            route_template="/unknown",
                        ),
                        started,
                    )
                    return

                raw_body = (
                    self.rfile.read(content_length) if content_length > 0 else b""
                )
                if api_router is not None:
                    header_map = {str(k): str(v) for k, v in self.headers.items()}
                    try:
                        response = api_router.handle_post(path, raw_body, header_map)
                    except Exception:
                        _LOGGER.exception("Unhandled error serving POST %s", path)
                        self._finish(
                            "POST",
                            HttpResponse(
                                status=HTTPStatus.INTERNAL_SERVER_ERROR,
                                content_type="application/json; charset=utf-8",
                                body=b'{"error":"internal_error","message":"Internal server error"}',
                                route_template="/error",
                            ),
                            started,
                        )
                        return
                    if response is not None:
                        self._finish("POST", response, started)
                        return

                self._finish(
                    "POST",
                    HttpResponse(
                        status=HTTPStatus.NOT_FOUND,
                        content_type="application/json; charset=utf-8",
                        body=b'{"error":"not_found"}',
                        route_template="/unknown",
                    ),
                    started,
                )

            def log_message(self, format: str, *args: object) -> None:
                return

            def _finish(
                self,
                method: str,
                response: HttpResponse,
                started: float,
            ) -> None:
                duration = time.monotonic() - started
                metrics_sink.record_http_request(
                    method=method,
                    route=response.route_template,
                    status=int(response.status),
                    duration_seconds=duration,
                )
                self.send_response(int(response.status))
                self.send_header("Content-Type", response.content_type)
                self.send_header("Content-Length", str(len(response.body)))
                self.send_header("Cache-Control", "no-store")
                for header_name, header_value in response.extra_headers:
                    self.send_header(header_name, header_value)
                self.end_headers()
                self.wfile.write(response.body)

        return _OpsRequestHandler
