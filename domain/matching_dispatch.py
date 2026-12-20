import itertools
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from domain.errors import QuantumDomainError
from domain.ising_model import IsingHamiltonian
from domain.qubo_model import QuboModel

_EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(d_lambda / 2.0) ** 2)
    )
    return 2.0 * _EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


@dataclass(frozen=True)
class AnonymizedOrderNode:
    order_index: int
    weight_kg: float
    pickup_lat: float
    pickup_lon: float


@dataclass(frozen=True)
class AnonymizedCourierNode:
    courier_index: int
    capacity_kg: float
    current_lat: float
    current_lon: float


@dataclass(frozen=True)
class MatchingDispatchProblem:
    orders: Tuple[AnonymizedOrderNode, ...]
    couriers: Tuple[AnonymizedCourierNode, ...]
    lambda_order: float
    lambda_courier: float
    lambda_capacity: float
    depth_p: int
    workload_key: str
    reuse_frozen_angles: bool = True
    wait_for_qpu_result: bool = True

    def __post_init__(self) -> None:
        m = len(self.orders)
        k = len(self.couriers)
        if m < 2 or k < 2:
            raise QuantumDomainError("Matching dispatch requires at least 2 orders and 2 couriers")
        if m > k:
            raise QuantumDomainError("Number of orders cannot exceed available couriers")
        if self.depth_p < 1 or self.depth_p > 4:
            raise QuantumDomainError("QAOA depth_p must be between 1 and 4")
        if self.lambda_order <= 0.0 or self.lambda_courier <= 0.0 or self.lambda_capacity <= 0.0:
            raise QuantumDomainError("Lagrange penalty multipliers must be positive")

    @property
    def num_qubits(self) -> int:
        return len(self.orders) * len(self.couriers)

    def distance_matrix_km(self) -> Tuple[Tuple[float, ...], ...]:
        rows: List[Tuple[float, ...]] = []
        for order in self.orders:
            row = tuple(
                haversine_km(
                    order.pickup_lat,
                    order.pickup_lon,
                    courier.current_lat,
                    courier.current_lon,
                )
                for courier in self.couriers
            )
            rows.append(row)
        return tuple(rows)

    def to_qubo(self) -> QuboModel:
        m = len(self.orders)
        k = len(self.couriers)
        n = m * k
        distances = self.distance_matrix_km()
        max_dist = max(max(row) for row in distances)
        scale = max_dist if max_dist > 1e-9 else 1.0

        linear: List[float] = [0.0] * n
        quadratic: Dict[Tuple[int, int], float] = {}
        offset = 0.0

        def var_idx(i: int, j: int) -> int:
            return i * k + j

        def add_quad(u: int, v: int, val: float) -> None:
            left, right = (u, v) if u < v else (v, u)
            quadratic[(left, right)] = quadratic.get((left, right), 0.0) + val

        for i in range(m):
            for j in range(k):
                idx = var_idx(i, j)
                linear[idx] += distances[i][j] / scale
                if self.orders[i].weight_kg > self.couriers[j].capacity_kg:
                    linear[idx] += self.lambda_capacity

        for i in range(m):
            offset += self.lambda_order
            for j in range(k):
                linear[var_idx(i, j)] -= self.lambda_order
            for j1 in range(k):
                for j2 in range(j1 + 1, k):
                    add_quad(var_idx(i, j1), var_idx(i, j2), 2.0 * self.lambda_order)

        if m == k:
            for j in range(k):
                offset += self.lambda_courier
                for i in range(m):
                    linear[var_idx(i, j)] -= self.lambda_courier
                for i1 in range(m):
                    for i2 in range(i1 + 1, m):
                        add_quad(
                            var_idx(i1, j),
                            var_idx(i2, j),
                            2.0 * self.lambda_courier,
                        )
        else:
            for j in range(k):
                for i1 in range(m):
                    for i2 in range(i1 + 1, m):
                        add_quad(
                            var_idx(i1, j),
                            var_idx(i2, j),
                            self.lambda_courier,
                        )

        return QuboModel(
            num_variables=n,
            linear=tuple(linear),
            quadratic=quadratic,
            constant_offset=offset,
        )

    def to_ising_hamiltonian(self) -> IsingHamiltonian:
        return self.to_qubo().to_ising_hamiltonian()

    def with_penalties(
        self,
        lambda_order: float,
        lambda_courier: float,
        lambda_capacity: float,
    ) -> "MatchingDispatchProblem":
        return MatchingDispatchProblem(
            orders=self.orders,
            couriers=self.couriers,
            lambda_order=lambda_order,
            lambda_courier=lambda_courier,
            lambda_capacity=lambda_capacity,
            depth_p=self.depth_p,
            workload_key=self.workload_key,
            reuse_frozen_angles=self.reuse_frozen_angles,
            wait_for_qpu_result=self.wait_for_qpu_result,
        )

    @classmethod
    def from_payload_json(cls, payload_json: str) -> "MatchingDispatchProblem":
        if not payload_json.strip():
            return cls.default_3x3_problem()
        try:
            parsed = json.loads(payload_json)
        except json.JSONDecodeError as exc:
            raise QuantumDomainError(f"Invalid Matching QAOA payload JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise QuantumDomainError("Matching QAOA payload must be a JSON object")

        default_problem = cls.default_3x3_problem()
        raw_orders = parsed.get("orders")
        raw_couriers = parsed.get("couriers")
        orders: Tuple[AnonymizedOrderNode, ...]
        couriers: Tuple[AnonymizedCourierNode, ...]
        default_key: str

        if raw_orders is None and raw_couriers is None:
            orders = default_problem.orders
            couriers = default_problem.couriers
            default_key = default_problem.workload_key
        else:
            if not isinstance(raw_orders, list) or not isinstance(raw_couriers, list):
                raise QuantumDomainError(
                    "Both orders and couriers must be provided as lists"
                )
            parsed_orders: List[AnonymizedOrderNode] = []
            for idx, item in enumerate(raw_orders):
                if not isinstance(item, dict):
                    raise QuantumDomainError(f"Order at index {idx} must be an object")
                if "pickup_lat" not in item or "pickup_lon" not in item:
                    raise QuantumDomainError(
                        f"Order at index {idx} requires pickup_lat and pickup_lon"
                    )
                try:
                    parsed_orders.append(
                        AnonymizedOrderNode(
                            order_index=int(item.get("order_index", idx)),
                            weight_kg=float(item.get("weight_kg", 1.0)),
                            pickup_lat=float(item["pickup_lat"]),
                            pickup_lon=float(item["pickup_lon"]),
                        )
                    )
                except (TypeError, ValueError) as exc:
                    raise QuantumDomainError(f"Invalid order at index {idx}: {exc}") from exc
            parsed_couriers: List[AnonymizedCourierNode] = []
            for idx, item in enumerate(raw_couriers):
                if not isinstance(item, dict):
                    raise QuantumDomainError(f"Courier at index {idx} must be an object")
                if "current_lat" not in item or "current_lon" not in item:
                    raise QuantumDomainError(
                        f"Courier at index {idx} requires current_lat and current_lon"
                    )
                try:
                    parsed_couriers.append(
                        AnonymizedCourierNode(
                            courier_index=int(item.get("courier_index", idx)),
                            capacity_kg=float(item.get("capacity_kg", 20.0)),
                            current_lat=float(item["current_lat"]),
                            current_lon=float(item["current_lon"]),
                        )
                    )
                except (TypeError, ValueError) as exc:
                    raise QuantumDomainError(
                        f"Invalid courier at index {idx}: {exc}"
                    ) from exc
            orders = tuple(parsed_orders)
            couriers = tuple(parsed_couriers)
            default_key = f"matching-dispatch-{len(orders)}x{len(couriers)}"

        try:
            lambda_order = float(parsed.get("lambda_order", default_problem.lambda_order))
            lambda_courier = float(
                parsed.get("lambda_courier", default_problem.lambda_courier)
            )
            lambda_capacity = float(
                parsed.get("lambda_capacity", default_problem.lambda_capacity)
            )
            depth_p = int(parsed.get("depth_p", default_problem.depth_p))
            workload_key = str(parsed.get("workload_key", default_key))
            reuse_frozen_angles = bool(parsed.get("reuse_frozen_angles", True))
            wait_for_qpu_result = bool(parsed.get("wait_for_qpu_result", True))
        except (TypeError, ValueError) as exc:
            raise QuantumDomainError(f"Invalid Matching QAOA parameter: {exc}") from exc

        return cls(
            orders=orders,
            couriers=couriers,
            lambda_order=lambda_order,
            lambda_courier=lambda_courier,
            lambda_capacity=lambda_capacity,
            depth_p=depth_p,
            workload_key=workload_key,
            reuse_frozen_angles=reuse_frozen_angles,
            wait_for_qpu_result=wait_for_qpu_result,
        )

    @classmethod
    def default_3x3_problem(cls) -> "MatchingDispatchProblem":
        return cls(
            orders=(
                AnonymizedOrderNode(0, 3.0, -6.2000, 106.8200),
                AnonymizedOrderNode(1, 12.0, -6.2015, 106.8320),
                AnonymizedOrderNode(2, 4.0, -6.2180, 106.8450),
            ),
            couriers=(
                AnonymizedCourierNode(0, 15.0, -6.2005, 106.8260),
                AnonymizedCourierNode(1, 10.0, -6.2005, 106.8120),
                AnonymizedCourierNode(2, 15.0, -6.2190, 106.8500),
            ),
            lambda_order=2.0,
            lambda_courier=2.0,
            lambda_capacity=3.0,
            depth_p=1,
            workload_key="matching-dispatch-3x3",
        )

    @classmethod
    def default_4x4_problem(cls) -> "MatchingDispatchProblem":
        return cls(
            orders=(
                AnonymizedOrderNode(0, 2.5, -6.2000, 106.8200),
                AnonymizedOrderNode(1, 14.0, -6.2020, 106.8330),
                AnonymizedOrderNode(2, 5.0, -6.2190, 106.8460),
                AnonymizedOrderNode(3, 3.0, -6.2280, 106.8580),
            ),
            couriers=(
                AnonymizedCourierNode(0, 15.0, -6.2005, 106.8260),
                AnonymizedCourierNode(1, 10.0, -6.2005, 106.8120),
                AnonymizedCourierNode(2, 20.0, -6.2200, 106.8500),
                AnonymizedCourierNode(3, 12.0, -6.2300, 106.8620),
            ),
            lambda_order=2.0,
            lambda_courier=2.0,
            lambda_capacity=3.0,
            depth_p=1,
            workload_key="matching-dispatch-4x4",
        )


@dataclass(frozen=True)
class DispatchAssignmentSolution:
    assignments: Tuple[Tuple[int, int], ...]
    total_distance_km: float
    bitstring: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "assignments": [
                {"order_index": o, "courier_index": c}
                for o, c in self.assignments
            ],
            "total_distance_km": self.total_distance_km,
            "bitstring": self.bitstring,
        }


@dataclass(frozen=True)
class MatchingDispatchMetrics:
    num_orders: int
    num_couriers: int
    num_qubits: int
    depth_p: int
    shots: int
    greedy_fifo: Optional[DispatchAssignmentSolution]
    hungarian_exact: DispatchAssignmentSolution
    feasible_shots: int
    feasible_solution_rate: float
    best_feasible_qaoa: Optional[DispatchAssignmentSolution]
    mean_feasible_distance_km: Optional[float]
    feasible_approximation_ratio: Optional[float]
    distance_gain_over_greedy_km: Optional[float]
    gammas: Tuple[float, ...]
    betas: Tuple[float, ...]
    reused_frozen_angles: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "num_orders": self.num_orders,
            "num_couriers": self.num_couriers,
            "num_qubits": self.num_qubits,
            "depth_p": self.depth_p,
            "shots": self.shots,
            "greedy_fifo": (
                None if self.greedy_fifo is None else self.greedy_fifo.to_dict()
            ),
            "hungarian_exact": self.hungarian_exact.to_dict(),
            "feasible_shots": self.feasible_shots,
            "feasible_solution_rate": self.feasible_solution_rate,
            "best_feasible_qaoa": (
                None
                if self.best_feasible_qaoa is None
                else self.best_feasible_qaoa.to_dict()
            ),
            "mean_feasible_distance_km": self.mean_feasible_distance_km,
            "feasible_approximation_ratio": self.feasible_approximation_ratio,
            "distance_gain_over_greedy_km": self.distance_gain_over_greedy_km,
            "gammas": list(self.gammas),
            "betas": list(self.betas),
            "reused_frozen_angles": self.reused_frozen_angles,
        }


class MatchingDispatchEvaluator:
    def solve_greedy_fifo(
        self,
        problem: MatchingDispatchProblem,
    ) -> DispatchAssignmentSolution:
        distances = problem.distance_matrix_km()
        m = len(problem.orders)
        k = len(problem.couriers)
        used_couriers: set[int] = set()
        pos_assignments: List[Tuple[int, int]] = []
        labeled_assignments: List[Tuple[int, int]] = []
        total_km = 0.0

        for i in range(m):
            best_j: Optional[int] = None
            best_dist = math.inf
            for j in range(k):
                if j in used_couriers:
                    continue
                if problem.orders[i].weight_kg > problem.couriers[j].capacity_kg:
                    continue
                if distances[i][j] < best_dist:
                    best_dist = distances[i][j]
                    best_j = j
            if best_j is None:
                raise QuantumDomainError(
                    f"Greedy FIFO found no feasible courier for order {problem.orders[i].order_index}"
                )
            used_couriers.add(best_j)
            pos_assignments.append((i, best_j))
            labeled_assignments.append(
                (problem.orders[i].order_index, problem.couriers[best_j].courier_index)
            )
            total_km += best_dist

        return DispatchAssignmentSolution(
            assignments=tuple(labeled_assignments),
            total_distance_km=total_km,
            bitstring=self._assignments_to_bitstring(pos_assignments, m, k),
        )

    def solve_hungarian_exact(
        self,
        problem: MatchingDispatchProblem,
    ) -> DispatchAssignmentSolution:
        distances = problem.distance_matrix_km()
        m = len(problem.orders)
        k = len(problem.couriers)
        best_km = math.inf
        best_pos_assignments: Optional[Tuple[Tuple[int, int], ...]] = None

        for perm in itertools.permutations(range(k), m):
            feasible = True
            total_km = 0.0
            for i, j in enumerate(perm):
                if problem.orders[i].weight_kg > problem.couriers[j].capacity_kg:
                    feasible = False
                    break
                total_km += distances[i][j]
            if feasible and total_km < best_km:
                best_km = total_km
                best_pos_assignments = tuple((i, j) for i, j in enumerate(perm))

        if best_pos_assignments is None:
            raise QuantumDomainError("No feasible bipartite courier assignment exists")

        labeled_assignments = tuple(
            (problem.orders[i].order_index, problem.couriers[j].courier_index)
            for i, j in best_pos_assignments
        )
        return DispatchAssignmentSolution(
            assignments=labeled_assignments,
            total_distance_km=best_km,
            bitstring=self._assignments_to_bitstring(best_pos_assignments, m, k),
        )

    def decode_feasible_bitstring(
        self,
        problem: MatchingDispatchProblem,
        bitstring: str,
    ) -> Optional[DispatchAssignmentSolution]:
        m = len(problem.orders)
        k = len(problem.couriers)
        if len(bitstring) != m * k:
            return None
        distances = problem.distance_matrix_km()
        used_couriers: set[int] = set()
        assignments: List[Tuple[int, int]] = []
        total_km = 0.0

        for i in range(m):
            chosen_for_order: List[int] = []
            for j in range(k):
                if bitstring[i * k + j] == "1":
                    chosen_for_order.append(j)
            if len(chosen_for_order) != 1:
                return None
            j = chosen_for_order[0]
            if j in used_couriers:
                return None
            if problem.orders[i].weight_kg > problem.couriers[j].capacity_kg:
                return None
            used_couriers.add(j)
            assignments.append(
                (problem.orders[i].order_index, problem.couriers[j].courier_index)
            )
            total_km += distances[i][j]

        return DispatchAssignmentSolution(
            assignments=tuple(assignments),
            total_distance_km=total_km,
            bitstring=bitstring,
        )

    def evaluate(
        self,
        problem: MatchingDispatchProblem,
        counts: Mapping[str, int],
        gammas: Tuple[float, ...],
        betas: Tuple[float, ...],
        reused_frozen_angles: bool,
    ) -> MatchingDispatchMetrics:
        total_shots = sum(counts.values())
        if total_shots <= 0:
            raise QuantumDomainError("Matching QAOA shot counts must be non-empty")

        greedy: Optional[DispatchAssignmentSolution]
        try:
            greedy = self.solve_greedy_fifo(problem)
        except QuantumDomainError:
            greedy = None
        exact = self.solve_hungarian_exact(problem)

        feasible_shots = 0
        feasible_distance_sum = 0.0
        best_feasible: Optional[DispatchAssignmentSolution] = None

        for bitstring, count in counts.items():
            if count <= 0:
                continue
            decoded = self.decode_feasible_bitstring(problem, bitstring)
            if decoded is None:
                continue
            feasible_shots += count
            feasible_distance_sum += count * decoded.total_distance_km
            if (
                best_feasible is None
                or decoded.total_distance_km < best_feasible.total_distance_km
            ):
                best_feasible = decoded

        mean_feasible_km: Optional[float] = None
        feasible_approx_ratio: Optional[float] = None
        gain_over_greedy_km: Optional[float] = None

        if feasible_shots > 0 and best_feasible is not None:
            mean_feasible_km = feasible_distance_sum / feasible_shots
            feasible_approx_ratio = (
                exact.total_distance_km / mean_feasible_km
                if mean_feasible_km > 1e-12
                else 1.0
            )
            if greedy is not None:
                gain_over_greedy_km = (
                    greedy.total_distance_km - best_feasible.total_distance_km
                )

        return MatchingDispatchMetrics(
            num_orders=len(problem.orders),
            num_couriers=len(problem.couriers),
            num_qubits=problem.num_qubits,
            depth_p=problem.depth_p,
            shots=total_shots,
            greedy_fifo=greedy,
            hungarian_exact=exact,
            feasible_shots=feasible_shots,
            feasible_solution_rate=feasible_shots / total_shots,
            best_feasible_qaoa=best_feasible,
            mean_feasible_distance_km=mean_feasible_km,
            feasible_approximation_ratio=feasible_approx_ratio,
            distance_gain_over_greedy_km=gain_over_greedy_km,
            gammas=gammas,
            betas=betas,
            reused_frozen_angles=reused_frozen_angles,
        )

    def _assignments_to_bitstring(
        self,
        assignments: Sequence[Tuple[int, int]],
        m: int,
        k: int,
    ) -> str:
        bits = ["0"] * (m * k)
        for i, j in assignments:
            bits[i * k + j] = "1"
        return "".join(bits)
