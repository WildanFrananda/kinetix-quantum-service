from dataclasses import dataclass
from typing import Dict, List, Tuple

from domain.errors import QuantumDomainError
from domain.ising_model import IsingCoupling, IsingHamiltonian


@dataclass(frozen=True)
class QuboModel:
    num_variables: int
    linear: Tuple[float, ...]
    quadratic: Dict[Tuple[int, int], float]
    constant_offset: float = 0.0

    def __post_init__(self) -> None:
        if self.num_variables <= 0:
            raise QuantumDomainError("QUBO num_variables must be positive")
        if len(self.linear) != self.num_variables:
            raise QuantumDomainError("QUBO linear length must match num_variables")
        for left, right in self.quadratic.keys():
            if left < 0 or right >= self.num_variables or left >= right:
                raise QuantumDomainError(
                    f"QUBO quadratic keys must satisfy 0 <= left < right < N, got ({left}, {right})"
                )

    def evaluate_bitstring(self, bitstring: str) -> float:
        if len(bitstring) != self.num_variables:
            raise QuantumDomainError(
                f"Expected {self.num_variables}-bit string, got {len(bitstring)}"
            )
        bits = [1.0 if ch == "1" else 0.0 for ch in bitstring]
        energy = self.constant_offset
        for idx, coeff in enumerate(self.linear):
            energy += coeff * bits[idx]
        for (left, right), coeff in self.quadratic.items():
            energy += coeff * bits[left] * bits[right]
        return energy

    def to_ising_hamiltonian(self) -> IsingHamiltonian:
        n = self.num_variables
        h_terms: List[float] = [-0.5 * coeff for coeff in self.linear]
        couplings: List[IsingCoupling] = []
        ising_offset = self.constant_offset + 0.5 * sum(self.linear)

        for (left, right), q_kl in sorted(self.quadratic.items()):
            if abs(q_kl) <= 1e-12:
                continue
            h_terms[left] -= 0.25 * q_kl
            h_terms[right] -= 0.25 * q_kl
            ising_offset += 0.25 * q_kl
            couplings.append(IsingCoupling(left=left, right=right, weight=0.25 * q_kl))

        return IsingHamiltonian(
            num_qubits=n,
            linear_terms=tuple(h_terms),
            couplings=tuple(couplings),
            constant_offset=ising_offset,
        )
