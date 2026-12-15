from abc import ABC, abstractmethod


class ArtifactStorePort(ABC):
    @abstractmethod
    def put_text(self, key: str, content: str, content_type: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def get_text(self, key: str) -> str:
        raise NotImplementedError
