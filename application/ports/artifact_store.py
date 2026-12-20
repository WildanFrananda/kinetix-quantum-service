from abc import ABC, abstractmethod
from typing import List


class ArtifactStorePort(ABC):
    @abstractmethod
    def put_text(self, key: str, content: str, content_type: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def get_text(self, key: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def list_keys(self, prefix: str) -> List[str]:
        raise NotImplementedError
