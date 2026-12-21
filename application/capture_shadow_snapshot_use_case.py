from application.ports.shadow_feed import ShadowFeedPort
from domain.shadow_feed import MatchingShadowSnapshot, WarehouseShadowSnapshot


class CaptureWarehouseShadowUseCase:
    def __init__(
        self,
        shadow_feed: ShadowFeedPort,
        max_local_sim_qubits: int,
    ) -> None:
        self._shadow_feed = shadow_feed
        self._max_local_sim_qubits = max_local_sim_qubits

    def execute(self, max_tasks: int = 6) -> WarehouseShadowSnapshot:
        upper = min(16, self._max_local_sim_qubits)
        clamped = max(2, min(max_tasks, upper))
        return self._shadow_feed.fetch_warehouse_wave_snapshot(max_tasks=clamped)


class CaptureMatchingShadowUseCase:
    def __init__(
        self,
        shadow_feed: ShadowFeedPort,
        max_local_sim_qubits: int,
    ) -> None:
        self._shadow_feed = shadow_feed
        self._max_local_sim_qubits = max_local_sim_qubits

    def execute(
        self,
        max_orders: int = 3,
        max_couriers: int = 3,
    ) -> MatchingShadowSnapshot:
        clamped_couriers = max(2, min(max_couriers, 4))
        max_orders_allowed = min(4, clamped_couriers, self._max_local_sim_qubits // clamped_couriers)
        clamped_orders = max(2, min(max_orders, max(2, max_orders_allowed)))
        return self._shadow_feed.fetch_matching_dispatch_snapshot(
            max_orders=clamped_orders,
            max_couriers=clamped_couriers,
            max_qubits=self._max_local_sim_qubits,
        )
