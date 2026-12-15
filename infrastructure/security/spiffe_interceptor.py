from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Optional, Sequence, TypeVar

import grpc

from domain.spiffe_policy import SpiffeAllowList

_SAN_KEY = "x509_subject_alternative_name"
_LOGGER = logging.getLogger(__name__)

RequestT = TypeVar("RequestT")
ResponseT = TypeVar("ResponseT")
UnaryBehavior = Callable[[RequestT, grpc.ServicerContext], ResponseT]

if TYPE_CHECKING:
    _InterceptorBase = grpc.ServerInterceptor[object, object]
else:
    _InterceptorBase = grpc.ServerInterceptor


class SpiffePeerAuthorizationInterceptor(_InterceptorBase):
    def __init__(self, allow_list: SpiffeAllowList) -> None:
        self._allow_list = allow_list

    def intercept_service(
        self,
        continuation: Callable[
            [grpc.HandlerCallDetails],
            Optional[grpc.RpcMethodHandler[object, object]],
        ],
        handler_call_details: grpc.HandlerCallDetails,
    ) -> Optional[grpc.RpcMethodHandler[object, object]]:
        method = str(getattr(handler_call_details, "method", "") or "")
        handler = continuation(handler_call_details)
        if handler is None:
            return None

        if handler.unary_unary is not None:
            return grpc.unary_unary_rpc_method_handler(
                self._guard_unary(handler.unary_unary, method),
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        return handler

    def _guard_unary(
        self,
        behavior: UnaryBehavior[RequestT, ResponseT],
        method: str,
    ) -> UnaryBehavior[RequestT, ResponseT]:
        def wrapped(request: RequestT, context: grpc.ServicerContext) -> ResponseT:
            auth_context = context.auth_context()
            raw_sans: Sequence[object] = auth_context.get(_SAN_KEY, [])
            caller = self._allow_list.extract_service(raw_sans)
            if caller is None:
                _LOGGER.warning("Refused gRPC call %s without trusted SPIFFE SAN", method)
                context.abort(
                    grpc.StatusCode.UNAUTHENTICATED,
                    "A client certificate carrying a trusted SPIFFE ID is required",
                )
            if not self._allow_list.is_allowed(caller, method):
                _LOGGER.warning(
                    "Refused gRPC call %s from caller %s",
                    method,
                    caller,
                )
                context.abort(
                    grpc.StatusCode.PERMISSION_DENIED,
                    "Caller is not permitted to invoke this RPC method",
                )
            return behavior(request, context)

        return wrapped
