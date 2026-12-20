import json
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

from domain.errors import QuantumDomainError
from domain.ising_model import (
    ExactIsingSolution,
    IsingCoupling,
    IsingExactSolver,
    IsingHamiltonian,
)


@dataclass(frozen=True)
class FulfillmentTaskNode:
    task_index: int
    zone_id: int
    urgency_bias: float


@dataclass(frozen=True)
class WarehouseWaveProblem:
    tasks: Tuple[FulfillmentTaskNode, ...]
    same_zone_affinity: float
    balance_penalty: float
    depth_p: int
    workload_key: str
    coupling_edges: Optional[Tuple[Tuple[int, int], ...]] = None
    reuse_frozen_angles: bool = True
    wait_for_qpu_result: bool = True

    def __post_init__(self) -> None:
        if len(self.tasks) < 2:
            raise QuantumDomainError("Warehouse wave batching requires at least 2 tasks")
        if self.depth_p < 1 or self.depth_p > 4:
            raise QuantumDomainError("QAOA depth_p must be between 1 and 4")
        if self.same_zone_affinity < 0.0 or self.balance_penalty < 0.0:
            raise QuantumDomainError("Weights must be non-negative")
        if self.coupling_edges is not None:
            num_tasks = len(self.tasks)
            for edge in self.coupling_edges:
                if len(edge) != 2:
                    raise QuantumDomainError("Each coupling edge must be a 2-element pair")
                left, right = edge
                if left < 0 or left >= num_tasks or right < 0 or right >= num_tasks:
                    raise QuantumDomainError(
                        f"Coupling edge out of range: ({left}, {right})"
                    )
                if left == right:
                    raise QuantumDomainError(
                        f"Coupling edge must connect distinct tasks: ({left}, {right})"
                    )

    def to_ising_hamiltonian(self) -> IsingHamiltonian:
        n = len(self.tasks)
        linear_terms = tuple(-task.urgency_bias for task in self.tasks)
        edge_pairs: List[Tuple[int, int]]
        if self.coupling_edges is not None:
            edge_pairs = list(self.coupling_edges)
        else:
            edge_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

        couplings: List[IsingCoupling] = []
        for left, right in edge_pairs:
            same_zone = self.tasks[left].zone_id == self.tasks[right].zone_id
            zone_term = -self.same_zone_affinity if same_zone else 0.0
            weight = zone_term + (2.0 * self.balance_penalty)
            if abs(weight) > 1e-12:
                couplings.append(IsingCoupling(left=left, right=right, weight=weight))

        return IsingHamiltonian(
            num_qubits=n,
            linear_terms=linear_terms,
            couplings=tuple(couplings),
        )

    @classmethod
    def from_payload_json(cls, payload_json: str) -> "WarehouseWaveProblem":
        if not payload_json.strip():
            return cls.default_six_task_problem()
        try:
            parsed = json.loads(payload_json)
        except json.JSONDecodeError as exc:
            raise QuantumDomainError(f"Invalid Warehouse QAOA payload JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise QuantumDomainError("Warehouse QAOA payload must be a JSON object")

        default_problem = cls.default_six_task_problem()
        raw_tasks = parsed.get("tasks")
        tasks: Tuple[FulfillmentTaskNode, ...]
        default_edges: Optional[Tuple[Tuple[int, int], ...]]
        default_key: str

        if raw_tasks is None:
            tasks = default_problem.tasks
            default_edges = default_problem.coupling_edges
            default_key = default_problem.workload_key
        else:
            if not isinstance(raw_tasks, list) or len(raw_tasks) < 2:
                raise QuantumDomainError(
                    "Warehouse wave batching requires a tasks list with at least 2 items"
                )
            parsed_tasks: List[FulfillmentTaskNode] = []
            for idx, item in enumerate(raw_tasks):
                if not isinstance(item, dict):
                    raise QuantumDomainError("Each task must be an object")
                try:
                    parsed_tasks.append(
                        FulfillmentTaskNode(
                            task_index=int(item.get("task_index", idx)),
                            zone_id=int(item.get("zone_id", 0)),
                            urgency_bias=float(item.get("urgency_bias", 0.0)),
                        )
                    )
                except (TypeError, ValueError) as exc:
                    raise QuantumDomainError(f"Invalid task item at index {idx}: {exc}") from exc
            tasks = tuple(parsed_tasks)
            default_edges = None
            default_key = f"warehouse-wave-{len(tasks)}q"

        raw_edges = parsed.get("coupling_edges")
        coupling_edges: Optional[Tuple[Tuple[int, int], ...]] = default_edges
        if raw_edges is not None:
            if not isinstance(raw_edges, list):
                raise QuantumDomainError("coupling_edges must be a list of pairs")
            parsed_edges: List[Tuple[int, int]] = []
            for edge in raw_edges:
                if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                    raise QuantumDomainError("Each coupling edge must be a 2-element pair")
                try:
                    parsed_edges.append((int(edge[0]), int(edge[1])))
                except (TypeError, ValueError) as exc:
                    raise QuantumDomainError(f"Invalid coupling edge: {exc}") from exc
            coupling_edges = tuple(parsed_edges)

        try:
            same_zone_affinity = float(
                parsed.get("same_zone_affinity", default_problem.same_zone_affinity)
            )
            balance_penalty = float(
                parsed.get("balance_penalty", default_problem.balance_penalty)
            )
            depth_p = int(parsed.get("depth_p", default_problem.depth_p))
            workload_key = str(parsed.get("workload_key", default_key))
            reuse_frozen_angles = bool(parsed.get("reuse_frozen_angles", True))
            wait_for_qpu_result = bool(parsed.get("wait_for_qpu_result", True))
        except (TypeError, ValueError) as exc:
            raise QuantumDomainError(f"Invalid Warehouse QAOA parameter: {exc}") from exc

        return cls(
            tasks=tasks,
            same_zone_affinity=same_zone_affinity,
            balance_penalty=balance_penalty,
            depth_p=depth_p,
            workload_key=workload_key,
            coupling_edges=coupling_edges,
            reuse_frozen_angles=reuse_frozen_angles,
            wait_for_qpu_result=wait_for_qpu_result,
        )

    @classmethod
    def default_six_task_problem(cls) -> "WarehouseWaveProblem":
        return cls(
            tasks=(
                FulfillmentTaskNode(task_index=0, zone_id=0, urgency_bias=0.6),
                FulfillmentTaskNode(task_index=1, zone_id=0, urgency_bias=0.4),
                FulfillmentTaskNode(task_index=2, zone_id=1, urgency_bias=0.1),
                FulfillmentTaskNode(task_index=3, zone_id=1, urgency_bias=0.2),
                FulfillmentTaskNode(task_index=4, zone_id=2, urgency_bias=0.0),
                FulfillmentTaskNode(task_index=5, zone_id=2, urgency_bias=0.0),
            ),
            same_zone_affinity=1.5,
            balance_penalty=0.35,
            depth_p=1,
            workload_key="warehouse-wave-6q-lattice",
            coupling_edges=((0, 1), (0, 3), (1, 4), (2, 3), (3, 4), (4, 5)),
        )


@dataclass(frozen=True)
class WarehouseWaveMetrics:
    num_tasks: int
    depth_p: int
    shots: int
    exact_min_energy: float
    exact_max_energy: float
    exact_optimal_bitstring: str
    expected_energy: float
    best_shot_energy: float
    best_shot_bitstring: str
    approximation_ratio: float
    best_shot_ratio: float
    wave_a_tasks: Tuple[int, ...]
    wave_b_tasks: Tuple[int, ...]
    gammas: Tuple[float, ...]
    betas: Tuple[float, ...]
    reused_frozen_angles: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "num_tasks": self.num_tasks,
            "depth_p": self.depth_p,
            "shots": self.shots,
            "exact_min_energy": self.exact_min_energy,
            "exact_max_energy": self.exact_max_energy,
            "exact_optimal_bitstring": self.exact_optimal_bitstring,
            "expected_energy": self.expected_energy,
            "best_shot_energy": self.best_shot_energy,
            "best_shot_bitstring": self.best_shot_bitstring,
            "approximation_ratio": self.approximation_ratio,
            "best_shot_ratio": self.best_shot_ratio,
            "wave_a_tasks": list(self.wave_a_tasks),
            "wave_b_tasks": list(self.wave_b_tasks),
            "gammas": list(self.gammas),
            "betas": list(self.betas),
            "reused_frozen_angles": self.reused_frozen_angles,
        }


class WarehouseWaveEvaluator:
    def __init__(self) -> None:
        self._solver = IsingExactSolver()

    def solve_exact(self, hamiltonian: IsingHamiltonian) -> ExactIsingSolution:
        return self._solver.solve(hamiltonian)

    def evaluate(
        self,
        problem: WarehouseWaveProblem,
        hamiltonian: IsingHamiltonian,
        exact: ExactIsingSolution,
        counts: Mapping[str, int],
        gammas: Tuple[float, ...],
        betas: Tuple[float, ...],
        reused_frozen_angles: bool,
    ) -> WarehouseWaveMetrics:
        total_shots = sum(counts.values())
        expected_e = hamiltonian.expected_energy(counts)
        best_bits, best_e = hamiltonian.best_shot_energy(counts)
        approx_ratio = self._solver.approximation_ratio(expected_e, exact)
        best_ratio = self._solver.approximation_ratio(best_e, exact)
        wave_a = tuple(
            problem.tasks[idx].task_index
            for idx, bit in enumerate(best_bits)
            if bit == "0"
        )
        wave_b = tuple(
            problem.tasks[idx].task_index
            for idx, bit in enumerate(best_bits)
            if bit == "1"
        )
        return WarehouseWaveMetrics(
            num_tasks=len(problem.tasks),
            depth_p=problem.depth_p,
            shots=total_shots,
            exact_min_energy=exact.min_energy,
            exact_max_energy=exact.max_energy,
            exact_optimal_bitstring=exact.optimal_bitstring,
            expected_energy=expected_e,
            best_shot_energy=best_e,
            best_shot_bitstring=best_bits,
            approximation_ratio=approx_ratio,
            best_shot_ratio=best_ratio,
            wave_a_tasks=wave_a,
            wave_b_tasks=wave_b,
            gammas=gammas,
            betas=betas,
            reused_frozen_angles=reused_frozen_angles,
        )
