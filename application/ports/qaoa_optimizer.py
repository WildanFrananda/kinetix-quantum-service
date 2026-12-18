from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple

from domain.ising_model import IsingHamiltonian


@dataclass(frozen=True)
class QaoaWarmStartResult:
    gammas: Tuple[float, ...]
    betas: Tuple[float, ...]
    predicted_energy: float
    optimizer_evaluations: int
    duration_seconds: float


class QaoaOptimizerPort(ABC):
    @abstractmethod
    def optimize(
        self,
        hamiltonian: IsingHamiltonian,
        depth_p: int,
    ) -> QaoaWarmStartResult:
        raise NotImplementedError
