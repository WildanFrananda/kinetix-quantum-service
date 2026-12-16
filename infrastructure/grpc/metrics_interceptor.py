from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, TypeVar

import grpc

from infrastructure.observability.prometheus_metrics import PrometheusMetricsSink

RequestT = TypeVar("RequestT")
ResponseT = TypeVar("ResponseT")
UnaryBehavior = Callable[[RequestT, grpc.ServicerContext], ResponseT]

if TYPE_CHECKING:
    _InterceptorBase = grpc.ServerInterceptor[object, object]
else:
    _InterceptorBase = grpc.ServerInterceptor


class GrpcMetricsInterceptor(_InterceptorBase):
    def __init__(self, metrics_sink: PrometheusMetricsSink) -> None:
        self._metrics_sink = metrics_sink

    def intercept_service(
        self,
        continuation: Callable[
            [grpc.HandlerCallDetails],
            Optional[grpc.RpcMethodHandler[object, object]],
        ],
        handler_call_details: grpc.HandlerCallDetails,
    ) -> Optional[grpc.RpcMethodHandler[object, object]]:
        handler = continuation(handler_call_details)
        if handler is None or handler.unary_unary is None:
            return handler

        method = str(getattr(handler_call_details, "method", "") or "unknown")
        return grpc.unary_unary_rpc_method_handler(
            self._wrap_unary(handler.unary_unary, method),
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )

    def _wrap_unary(
        self,
        behavior: UnaryBehavior[RequestT, ResponseT],
        method: str,
    ) -> UnaryBehavior[RequestT, ResponseT]:
        metrics_sink = self._metrics_sink

        def wrapped(request: RequestT, context: grpc.ServicerContext) -> ResponseT:
            try:
                response = behavior(request, context)
            except grpc.RpcError as exc:
                code = exc.code()
                code_name = code.name if code is not None else "UNKNOWN"
                metrics_sink.record_grpc_server_call(method, code_name)
                raise
            except Exception:
                metrics_sink.record_grpc_server_call(method, "INTERNAL")
                raise
            metrics_sink.record_grpc_server_call(method, "OK")
            return response

        return wrapped
