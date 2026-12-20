import math
from dataclasses import dataclass
from typing import Mapping, Tuple

from domain.errors import QuantumDomainError


@dataclass(frozen=True)
class IsingCoupling:
    left: int
    right: int
    weight: float

    def __post_init__(self) -> None:
        if self.left < 0 or self.right < 0 or self.left == self.right:
            raise QuantumDomainError(
                f"Invalid Ising coupling indices: ({self.left}, {self.right})"
            )


@dataclass(frozen=True)
class IsingHamiltonian:
    num_qubits: int
    linear_terms: Tuple[float, ...]
    couplings: Tuple[IsingCoupling, ...]
    constant_offset: float = 0.0

    def __post_init__(self) -> None:
        if self.num_qubits <= 0:
            raise QuantumDomainError("num_qubits must be positive")
        if len(self.linear_terms) != self.num_qubits:
            raise QuantumDomainError(
                "linear_terms length must match num_qubits"
            )
        for coupling in self.couplings:
            if coupling.left >= self.num_qubits or coupling.right >= self.num_qubits:
                raise QuantumDomainError(
                    f"Coupling ({coupling.left}, {coupling.right}) out of range"
                )

    def energy_of_bitstring(self, bitstring: str) -> float:
        if len(bitstring) != self.num_qubits:
            raise QuantumDomainError(
                f"Expected {self.num_qubits}-bit string, got {len(bitstring)}"
            )
        spins = [1.0 if ch == "0" else -1.0 for ch in bitstring]
        energy = self.constant_offset
        for idx, h_val in enumerate(self.linear_terms):
            energy += h_val * spins[idx]
        for coupling in self.couplings:
            energy += coupling.weight * spins[coupling.left] * spins[coupling.right]
        return energy

    def expected_energy(self, counts: Mapping[str, int]) -> float:
        total = sum(counts.values())
        if total <= 0:
            raise QuantumDomainError("Shot counts must be non-empty")
        weighted_sum = 0.0
        for bitstring, count in counts.items():
            weighted_sum += count * self.energy_of_bitstring(bitstring)
        return weighted_sum / total

    def best_shot_energy(self, counts: Mapping[str, int]) -> Tuple[str, float]:
        if not counts:
            raise QuantumDomainError("Shot counts must be non-empty")
        best_bits = ""
        best_energy = math.inf
        for bitstring in sorted(counts.keys()):
            if counts[bitstring] <= 0:
                continue
            energy = self.energy_of_bitstring(bitstring)
            if energy < best_energy:
                best_energy = energy
                best_bits = bitstring
        if not best_bits:
            raise QuantumDomainError("Shot counts must contain positive counts")
        return best_bits, best_energy

    def build_qsharp_entrypoint(
        self,
        gammas: Tuple[float, ...],
        betas: Tuple[float, ...],
    ) -> str:
        if len(gammas) != len(betas) or not gammas:
            raise QuantumDomainError("gammas and betas must have equal non-zero length")
        h_str = ", ".join(self._format_double(val) for val in self.linear_terms)
        lefts_str = ", ".join(str(c.left) for c in self.couplings)
        rights_str = ", ".join(str(c.right) for c in self.couplings)
        weights_str = ", ".join(self._format_double(c.weight) for c in self.couplings)
        gammas_str = ", ".join(self._format_double(val) for val in gammas)
        betas_str = ", ".join(self._format_double(val) for val in betas)
        return (
            "Kinetix.Quantum.Workloads.RunIsingQaoa("
            f"{self.num_qubits}, [{h_str}], "
            f"[{lefts_str}], [{rights_str}], [{weights_str}], "
            f"[{gammas_str}], [{betas_str}])"
        )

    @staticmethod
    def _format_double(value: float) -> str:
        normalized = 0.0 if value == 0.0 else value
        text = f"{normalized:.12g}"
        if "." not in text and "e" not in text and "E" not in text:
            return f"{text}.0"
        return text


@dataclass(frozen=True)
class ExactIsingSolution:
    min_energy: float
    max_energy: float
    optimal_bitstring: str


class IsingExactSolver:
    def solve(self, hamiltonian: IsingHamiltonian) -> ExactIsingSolution:
        n = hamiltonian.num_qubits
        if n > 16:
            raise QuantumDomainError(
                f"Exact Ising solver is capped at 16 qubits, got {n}"
            )
        min_energy = math.inf
        max_energy = -math.inf
        optimal_bits = "0" * n

        for mask in range(1 << n):
            bits = format(mask, f"0{n}b")
            energy = hamiltonian.energy_of_bitstring(bits)
            if energy < min_energy:
                min_energy = energy
                optimal_bits = bits
            if energy > max_energy:
                max_energy = energy

        return ExactIsingSolution(
            min_energy=min_energy,
            max_energy=max_energy,
            optimal_bitstring=optimal_bits,
        )

    def approximation_ratio(
        self,
        energy: float,
        solution: ExactIsingSolution,
    ) -> float:
        span = solution.max_energy - solution.min_energy
        if span <= 1e-12:
            return 1.0
        return (solution.max_energy - energy) / span
