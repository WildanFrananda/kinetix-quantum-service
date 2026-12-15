from abc import ABC, abstractmethod
from typing import Optional

from domain.frozen_angles import FrozenQaoaAngles


class FrozenAngleRepositoryPort(ABC):
    @abstractmethod
    def save(self, angles: FrozenQaoaAngles) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_latest(
        self,
        workload_key: str,
        depth_p: int,
    ) -> Optional[FrozenQaoaAngles]:
        raise NotImplementedError
