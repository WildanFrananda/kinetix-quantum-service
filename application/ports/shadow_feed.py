from abc import ABC, abstractmethod

from domain.shadow_feed import MatchingShadowSnapshot, WarehouseShadowSnapshot


class ShadowFeedPort(ABC):
    @abstractmethod
    def fetch_warehouse_wave_snapshot(
        self,
        max_tasks: int,
    ) -> WarehouseShadowSnapshot:
        raise NotImplementedError

    @abstractmethod
    def fetch_matching_dispatch_snapshot(
        self,
        max_orders: int,
        max_couriers: int,
        max_qubits: int,
    ) -> MatchingShadowSnapshot:
        raise NotImplementedError
