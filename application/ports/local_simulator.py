from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Tuple

from domain.enums import OpenQasmVersion
from domain.grover_promo_search import FaultTolerantResourceEstimate


@dataclass(frozen=True)
class CompiledCircuitBundle:
    qs_sha256: str
    qir_ll: str
    qasm: str
    qasm_version: OpenQasmVersion
    num_qubits: int
    num_results: int
    gate_count: int


@dataclass(frozen=True)
class LocalSimulationResult:
    counts: Dict[str, int]
    raw_bitstrings: Tuple[str, ...]
    duration_seconds: float


class LocalSimulatorPort(ABC):
    @abstractmethod
    def compile_entrypoint(
        self,
        entrypoint: str,
        version: OpenQasmVersion = OpenQasmVersion.V2_0,
    ) -> CompiledCircuitBundle:
        raise NotImplementedError

    @abstractmethod
    def simulate_entrypoint(
        self,
        entrypoint: str,
        shots: int,
    ) -> LocalSimulationResult:
        raise NotImplementedError

    @abstractmethod
    def estimate_resources(
        self,
        entrypoint: str,
    ) -> FaultTolerantResourceEstimate:
        raise NotImplementedError
