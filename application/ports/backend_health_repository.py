from abc import ABC, abstractmethod
from typing import List

from domain.backend_health import BackendHealthRecord


class BackendHealthRepositoryPort(ABC):
    @abstractmethod
    def upsert(self, record: BackendHealthRecord) -> None:
        raise NotImplementedError

    @abstractmethod
    def list_all(self) -> List[BackendHealthRecord]:
        raise NotImplementedError
