from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

from domain.matching_dispatch import AnonymizedCourierNode, AnonymizedOrderNode
from domain.warehouse_wave import FulfillmentTaskNode


@dataclass(frozen=True)
class WarehouseShadowSnapshot:
    source: str
    tasks: Tuple[FulfillmentTaskNode, ...]
    total_pending_tasks: int
    captured_at: datetime
    sufficient_for_qaoa: bool
    reason: str
    payload: Optional[Dict[str, object]]

    @classmethod
    def build(
        cls,
        tasks: Sequence[FulfillmentTaskNode],
        total_pending_tasks: int,
        captured_at: datetime,
    ) -> "WarehouseShadowSnapshot":
        node_tuple = tuple(tasks)
        if len(node_tuple) < 2:
            return cls(
                source="live_warehouse_grpc",
                tasks=node_tuple,
                total_pending_tasks=total_pending_tasks,
                captured_at=captured_at,
                sufficient_for_qaoa=False,
                reason=(
                    f"Warehouse currently has {len(node_tuple)} pending task(s); "
                    "at least 2 are required for QAOA wave batching"
                ),
                payload=None,
            )

        serialized_tasks: List[Dict[str, object]] = [
            {
                "task_index": node.task_index,
                "zone_id": node.zone_id,
                "urgency_bias": node.urgency_bias,
            }
            for node in node_tuple
        ]
        payload: Dict[str, object] = {
            "tasks": serialized_tasks,
            "same_zone_affinity": 1.5,
            "balance_penalty": 0.35,
            "depth_p": 1,
            "workload_key": f"warehouse-wave-{len(node_tuple)}q-shadow",
            "reuse_frozen_angles": True,
        }
        return cls(
            source="live_warehouse_grpc",
            tasks=node_tuple,
            total_pending_tasks=total_pending_tasks,
            captured_at=captured_at,
            sufficient_for_qaoa=True,
            reason="",
            payload=payload,
        )


@dataclass(frozen=True)
class MatchingShadowSnapshot:
    source: str
    orders: Tuple[AnonymizedOrderNode, ...]
    couriers: Tuple[AnonymizedCourierNode, ...]
    total_pending_orders: int
    total_online_couriers: int
    captured_at: datetime
    sufficient_for_qaoa: bool
    reason: str
    payload: Optional[Dict[str, object]]

    @classmethod
    def build(
        cls,
        orders: Sequence[AnonymizedOrderNode],
        couriers: Sequence[AnonymizedCourierNode],
        total_pending_orders: int,
        total_online_couriers: int,
        captured_at: datetime,
        max_qubits: int,
    ) -> "MatchingShadowSnapshot":
        courier_tuple = tuple(couriers)
        order_list = list(orders)

        if len(courier_tuple) < 2 or len(order_list) < 2:
            return cls(
                source="live_matching_grpc",
                orders=tuple(order_list),
                couriers=courier_tuple,
                total_pending_orders=total_pending_orders,
                total_online_couriers=total_online_couriers,
                captured_at=captured_at,
                sufficient_for_qaoa=False,
                reason=(
                    f"Matching currently has {len(order_list)} active order(s) and "
                    f"{len(courier_tuple)} online courier(s); at least 2 of each are required for QAOA dispatch"
                ),
                payload=None,
            )

        max_orders_by_couriers = len(courier_tuple)
        max_orders_by_qubits = max(2, max_qubits // len(courier_tuple))
        allowed_orders = min(len(order_list), max_orders_by_couriers, max_orders_by_qubits)
        trimmed_orders = tuple(
            AnonymizedOrderNode(
                order_index=idx,
                weight_kg=order.weight_kg,
                pickup_lat=order.pickup_lat,
                pickup_lon=order.pickup_lon,
            )
            for idx, order in enumerate(order_list[:allowed_orders])
        )
        if len(trimmed_orders) * len(courier_tuple) > max_qubits:
            return cls(
                source="live_matching_grpc",
                orders=trimmed_orders,
                couriers=courier_tuple,
                total_pending_orders=total_pending_orders,
                total_online_couriers=total_online_couriers,
                captured_at=captured_at,
                sufficient_for_qaoa=False,
                reason=(
                    f"Bipartite dispatch size {len(trimmed_orders)}x{len(courier_tuple)} "
                    f"exceeds qubit ceiling {max_qubits}"
                ),
                payload=None,
            )

        serialized_orders: List[Dict[str, object]] = [
            {
                "order_index": item.order_index,
                "weight_kg": item.weight_kg,
                "pickup_lat": item.pickup_lat,
                "pickup_lon": item.pickup_lon,
            }
            for item in trimmed_orders
        ]
        serialized_couriers: List[Dict[str, object]] = [
            {
                "courier_index": item.courier_index,
                "capacity_kg": item.capacity_kg,
                "current_lat": item.current_lat,
                "current_lon": item.current_lon,
            }
            for item in courier_tuple
        ]
        payload: Dict[str, object] = {
            "orders": serialized_orders,
            "couriers": serialized_couriers,
            "lambda_order": 2.0,
            "lambda_courier": 2.0,
            "lambda_capacity": 3.0,
            "depth_p": 1,
            "workload_key": (
                f"matching-dispatch-{len(trimmed_orders)}x{len(courier_tuple)}-shadow"
            ),
            "reuse_frozen_angles": True,
        }
        return cls(
            source="live_matching_grpc",
            orders=trimmed_orders,
            couriers=courier_tuple,
            total_pending_orders=total_pending_orders,
            total_online_couriers=total_online_couriers,
            captured_at=captured_at,
            sufficient_for_qaoa=True,
            reason="",
            payload=payload,
        )
