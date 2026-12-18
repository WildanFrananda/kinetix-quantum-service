import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional

from domain.enums import BackendHealthStatus
from domain.errors import QuantumDomainError

_CLASSICAL_CHSH_BOUND = 2.0
_TSIRELSON_BOUND = 2.0 * math.sqrt(2.0)
_HEALTHY_BELL_FIDELITY = 0.85
_DEGRADED_CHSH_FLOOR = 1.5
_DEGRADED_BELL_FIDELITY = 0.70


@dataclass(frozen=True)
class ChshBasisCounts:
    ab: Mapping[str, int]
    ab_prime: Mapping[str, int]
    a_prime_b: Mapping[str, int]
    a_prime_b_prime: Mapping[str, int]


@dataclass(frozen=True)
class CalibrationProbeMetrics:
    bell_fidelity: float
    ghz4_fidelity: Optional[float]
    chsh_e_ab: float
    chsh_e_ab_prime: float
    chsh_e_a_prime_b: float
    chsh_e_a_prime_b_prime: float
    chsh_s: float
    chsh_abs_s: float
    violates_bell_inequality: bool
    tsirelson_ratio: float
    health_status: BackendHealthStatus
    shots_per_circuit: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "bell_fidelity": self.bell_fidelity,
            "ghz4_fidelity": self.ghz4_fidelity,
            "chsh_e_ab": self.chsh_e_ab,
            "chsh_e_ab_prime": self.chsh_e_ab_prime,
            "chsh_e_a_prime_b": self.chsh_e_a_prime_b,
            "chsh_e_a_prime_b_prime": self.chsh_e_a_prime_b_prime,
            "chsh_s": self.chsh_s,
            "chsh_abs_s": self.chsh_abs_s,
            "classical_bound": _CLASSICAL_CHSH_BOUND,
            "tsirelson_bound": _TSIRELSON_BOUND,
            "violates_bell_inequality": self.violates_bell_inequality,
            "tsirelson_ratio": self.tsirelson_ratio,
            "health_status": self.health_status.value,
            "shots_per_circuit": self.shots_per_circuit,
        }


class CalibrationProbeEvaluator:
    def bell_fidelity(self, counts: Mapping[str, int]) -> float:
        total = self._require_total(counts, "Bell")
        correlated = counts.get("00", 0) + counts.get("11", 0)
        return correlated / total

    def ghz4_fidelity(self, counts: Mapping[str, int]) -> float:
        total = self._require_total(counts, "GHZ-4")
        population = counts.get("0000", 0) + counts.get("1111", 0)
        return population / total

    def correlator(self, counts: Mapping[str, int]) -> float:
        total = self._require_total(counts, "CHSH basis")
        even = counts.get("00", 0) + counts.get("11", 0)
        odd = counts.get("01", 0) + counts.get("10", 0)
        return (even - odd) / total

    def classify_health(
        self,
        chsh_abs_s: float,
        bell_fidelity: float,
    ) -> BackendHealthStatus:
        if (
            chsh_abs_s > _CLASSICAL_CHSH_BOUND
            and bell_fidelity >= _HEALTHY_BELL_FIDELITY
        ):
            return BackendHealthStatus.HEALTHY
        if (
            chsh_abs_s > _DEGRADED_CHSH_FLOOR
            or bell_fidelity >= _DEGRADED_BELL_FIDELITY
        ):
            return BackendHealthStatus.DEGRADED
        return BackendHealthStatus.UNAVAILABLE

    def evaluate(
        self,
        bell_counts: Mapping[str, int],
        basis_counts: ChshBasisCounts,
        shots_per_circuit: int,
        ghz4_counts: Optional[Mapping[str, int]] = None,
    ) -> CalibrationProbeMetrics:
        bell_fid = self.bell_fidelity(bell_counts)
        ghz4_fid = (
            None if ghz4_counts is None else self.ghz4_fidelity(ghz4_counts)
        )
        e_ab = self.correlator(basis_counts.ab)
        e_ab_prime = self.correlator(basis_counts.ab_prime)
        e_a_prime_b = self.correlator(basis_counts.a_prime_b)
        e_a_prime_b_prime = self.correlator(basis_counts.a_prime_b_prime)
        chsh_s = e_ab + e_ab_prime + e_a_prime_b - e_a_prime_b_prime
        chsh_abs_s = abs(chsh_s)
        health = self.classify_health(chsh_abs_s, bell_fid)
        return CalibrationProbeMetrics(
            bell_fidelity=bell_fid,
            ghz4_fidelity=ghz4_fid,
            chsh_e_ab=e_ab,
            chsh_e_ab_prime=e_ab_prime,
            chsh_e_a_prime_b=e_a_prime_b,
            chsh_e_a_prime_b_prime=e_a_prime_b_prime,
            chsh_s=chsh_s,
            chsh_abs_s=chsh_abs_s,
            violates_bell_inequality=chsh_abs_s > _CLASSICAL_CHSH_BOUND,
            tsirelson_ratio=chsh_abs_s / _TSIRELSON_BOUND,
            health_status=health,
            shots_per_circuit=shots_per_circuit,
        )

    def _require_total(self, counts: Mapping[str, int], label: str) -> int:
        total = sum(counts.values())
        if total <= 0:
            raise QuantumDomainError(f"{label} counts must contain at least one shot")
        return total
