import json
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

from domain.errors import QuantumDomainError


@dataclass(frozen=True)
class PromoStackProblem:
    num_promos: int
    required_indices: Tuple[int, ...]
    forbidden_indices: Tuple[int, ...]
    exclusions: Tuple[Tuple[int, int], ...]
    iterations: Optional[int] = None
    include_resource_estimate: bool = True
    wait_for_qpu_result: bool = True

    def __post_init__(self) -> None:
        if self.num_promos < 2:
            raise QuantumDomainError("num_promos must be at least 2")
        for idx in self.required_indices:
            if idx < 0 or idx >= self.num_promos:
                raise QuantumDomainError(f"required index out of range: {idx}")
        if len(set(self.required_indices)) != len(self.required_indices):
            raise QuantumDomainError("required_indices must not contain duplicates")
        for idx in self.forbidden_indices:
            if idx < 0 or idx >= self.num_promos:
                raise QuantumDomainError(f"forbidden index out of range: {idx}")
        if len(set(self.forbidden_indices)) != len(self.forbidden_indices):
            raise QuantumDomainError("forbidden_indices must not contain duplicates")
        overlap = set(self.required_indices) & set(self.forbidden_indices)
        if overlap:
            raise QuantumDomainError(
                f"Promo indices cannot be both required and forbidden: {sorted(overlap)}"
            )
        for first, second in self.exclusions:
            if first < 0 or first >= self.num_promos or second < 0 or second >= self.num_promos:
                raise QuantumDomainError(
                    f"exclusion pair out of range: ({first}, {second})"
                )
            if first == second:
                raise QuantumDomainError(
                    f"exclusion pair indices must differ: ({first}, {second})"
                )
        if self.iterations is not None and self.iterations < 0:
            raise QuantumDomainError("iterations must be non-negative when specified")

    @property
    def total_qubits_required(self) -> int:
        return self.num_promos + len(self.exclusions)

    @classmethod
    def from_payload_json(cls, payload_json: str) -> "PromoStackProblem":
        if not payload_json.strip():
            return cls(
                num_promos=3,
                required_indices=(0, 2),
                forbidden_indices=(1,),
                exclusions=(),
            )
        try:
            parsed = json.loads(payload_json)
        except json.JSONDecodeError as exc:
            raise QuantumDomainError(f"Invalid Grover payload JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise QuantumDomainError("Grover payload must be a JSON object")
        try:
            num_promos = int(parsed.get("num_promos", 3))
            raw_required = parsed.get("required_indices", [])
            raw_forbidden = parsed.get("forbidden_indices", [])
            raw_exclusions = parsed.get("exclusions", [])
            if (
                not isinstance(raw_required, list)
                or not isinstance(raw_forbidden, list)
                or not isinstance(raw_exclusions, list)
            ):
                raise QuantumDomainError(
                    "required_indices, forbidden_indices, and exclusions must be lists"
                )
            required = tuple(int(x) for x in raw_required)
            forbidden = tuple(int(x) for x in raw_forbidden)
            exclusions: List[Tuple[int, int]] = []
            for pair in raw_exclusions:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise QuantumDomainError("Each exclusion must be a 2-element pair")
                exclusions.append((int(pair[0]), int(pair[1])))
            raw_iters = parsed.get("iterations")
            iterations = None if raw_iters is None else int(raw_iters)
        except QuantumDomainError:
            raise
        except (TypeError, ValueError) as exc:
            raise QuantumDomainError(f"Invalid Grover payload field: {exc}") from exc
        return cls(
            num_promos=num_promos,
            required_indices=required,
            forbidden_indices=forbidden,
            exclusions=tuple(exclusions),
            iterations=iterations,
            include_resource_estimate=bool(
                parsed.get("include_resource_estimate", True)
            ),
            wait_for_qpu_result=bool(parsed.get("wait_for_qpu_result", True)),
        )


@dataclass(frozen=True)
class ClassicalPromoBaseline:
    valid_bitstrings: Tuple[str, ...]
    solution_count: int
    search_space_size: int
    uniform_probability: float
    optimal_iterations: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "valid_bitstrings": list(self.valid_bitstrings),
            "solution_count": self.solution_count,
            "search_space_size": self.search_space_size,
            "uniform_probability": self.uniform_probability,
            "optimal_iterations": self.optimal_iterations,
        }


@dataclass(frozen=True)
class FaultTolerantResourceEstimate:
    logical_qubits: int
    physical_qubits: int
    t_count: int
    ccz_count: int
    rotation_count: int
    measurement_count: int
    runtime_nanoseconds: int
    rqops: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "logical_qubits": self.logical_qubits,
            "physical_qubits": self.physical_qubits,
            "t_count": self.t_count,
            "ccz_count": self.ccz_count,
            "rotation_count": self.rotation_count,
            "measurement_count": self.measurement_count,
            "runtime_nanoseconds": self.runtime_nanoseconds,
            "rqops": self.rqops,
        }


@dataclass(frozen=True)
class GroverPromoMetrics:
    num_promos: int
    total_qubits: int
    iterations: int
    shots: int
    classical_baseline: ClassicalPromoBaseline
    valid_stack_probability: float
    amplification_gain: float
    top_bitstring: str
    top_bitstring_is_valid: bool
    top_bitstring_probability: float
    counts: Dict[str, int]
    resource_estimate: Optional[FaultTolerantResourceEstimate]

    def to_dict(self) -> Dict[str, object]:
        return {
            "num_promos": self.num_promos,
            "total_qubits": self.total_qubits,
            "iterations": self.iterations,
            "shots": self.shots,
            "classical_baseline": self.classical_baseline.to_dict(),
            "valid_stack_probability": self.valid_stack_probability,
            "amplification_gain": self.amplification_gain,
            "top_bitstring": self.top_bitstring,
            "top_bitstring_is_valid": self.top_bitstring_is_valid,
            "top_bitstring_probability": self.top_bitstring_probability,
            "counts": self.counts,
            "resource_estimate": (
                None
                if self.resource_estimate is None
                else self.resource_estimate.to_dict()
            ),
        }


class GroverPromoEvaluator:
    def solve_classical_baseline(
        self,
        problem: PromoStackProblem,
    ) -> ClassicalPromoBaseline:
        n = problem.num_promos
        space = 1 << n
        valid: List[str] = []

        for mask in range(space):
            bits = [(mask >> (n - 1 - i)) & 1 for i in range(n)]
            if not all(bits[idx] == 1 for idx in problem.required_indices):
                continue
            if not all(bits[idx] == 0 for idx in problem.forbidden_indices):
                continue
            if any(bits[a] == 1 and bits[b] == 1 for a, b in problem.exclusions):
                continue
            valid.append("".join("1" if bit else "0" for bit in bits))

        solution_count = len(valid)
        uniform_prob = solution_count / space
        if solution_count == 0 or solution_count == space:
            optimal_iters = 0
        else:
            theta = math.asin(math.sqrt(uniform_prob))
            continuous_k = (math.pi / (4.0 * theta)) - 0.5
            candidates = sorted(
                {
                    0,
                    max(0, int(math.floor(continuous_k))),
                    max(0, int(math.ceil(continuous_k))),
                }
            )
            optimal_iters = 0
            best_prob = uniform_prob
            for candidate in candidates:
                prob = math.sin((2 * candidate + 1) * theta) ** 2
                if prob > best_prob + 1e-12:
                    best_prob = prob
                    optimal_iters = candidate

        return ClassicalPromoBaseline(
            valid_bitstrings=tuple(valid),
            solution_count=solution_count,
            search_space_size=space,
            uniform_probability=uniform_prob,
            optimal_iterations=optimal_iters,
        )

    def build_qsharp_entrypoint(
        self,
        problem: PromoStackProblem,
        iterations: int,
    ) -> str:
        req = ", ".join(str(i) for i in problem.required_indices)
        forb = ", ".join(str(i) for i in problem.forbidden_indices)
        exc_firsts = ", ".join(str(a) for a, _ in problem.exclusions)
        exc_seconds = ", ".join(str(b) for _, b in problem.exclusions)
        return (
            "Kinetix.Quantum.Workloads.SearchPromoStack("
            f"{problem.num_promos}, [{req}], [{forb}], "
            f"[{exc_firsts}], [{exc_seconds}], {iterations})"
        )

    def evaluate(
        self,
        problem: PromoStackProblem,
        baseline: ClassicalPromoBaseline,
        iterations: int,
        counts: Mapping[str, int],
        resource_estimate: Optional[FaultTolerantResourceEstimate] = None,
    ) -> GroverPromoMetrics:
        total_shots = sum(counts.values())
        if total_shots <= 0:
            raise QuantumDomainError("Grover shot counts must be non-empty")

        valid_set = set(baseline.valid_bitstrings)
        valid_hits = sum(
            count for bitstring, count in counts.items() if bitstring in valid_set
        )
        valid_prob = valid_hits / total_shots
        gain = (
            valid_prob / baseline.uniform_probability
            if baseline.uniform_probability > 0.0
            else 0.0
        )
        top_bitstring, top_count = max(
            counts.items(),
            key=lambda item: (item[1], item[0]),
        )
        return GroverPromoMetrics(
            num_promos=problem.num_promos,
            total_qubits=problem.total_qubits_required,
            iterations=iterations,
            shots=total_shots,
            classical_baseline=baseline,
            valid_stack_probability=valid_prob,
            amplification_gain=gain,
            top_bitstring=top_bitstring,
            top_bitstring_is_valid=top_bitstring in valid_set,
            top_bitstring_probability=top_count / total_shots,
            counts={str(k): int(v) for k, v in counts.items()},
            resource_estimate=resource_estimate,
        )
