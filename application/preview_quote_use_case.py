from dataclasses import dataclass
from typing import List, Tuple

from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.clock import ClockPort
from application.ports.local_simulator import CompiledCircuitBundle, LocalSimulatorPort
from application.ports.qpu_client import QpuClientPort, QpuQuote
from application.run_calibration_probe_use_case import CalibrationProbeOptions
from application.run_fair_tie_breaker_use_case import FairTieBreakerOptions
from domain.enums import ExecutionTarget, OpenQasmVersion, WorkloadType
from domain.errors import QpuUnavailableError, QuantumDomainError
from domain.fair_tie_breaker import FairTieBreakerEvaluator
from domain.grover_promo_search import GroverPromoEvaluator, PromoStackProblem
from domain.matching_dispatch import MatchingDispatchProblem
from domain.warehouse_wave import WarehouseWaveProblem

_MAX_GROVER_BASELINE_PROMOS = 20
_BELL_EP = "Kinetix.Quantum.Workloads.BellProbe()"
_GHZ4_EP = "Kinetix.Quantum.Workloads.Ghz4Probe()"
_CHSH_ENTRYPOINTS: Tuple[Tuple[str, str], ...] = (
    ("chsh_ab", "Kinetix.Quantum.Workloads.ChshAB()"),
    ("chsh_ab_prime", "Kinetix.Quantum.Workloads.ChshABPrime()"),
    ("chsh_a_prime_b", "Kinetix.Quantum.Workloads.ChshAPrimeB()"),
    ("chsh_a_prime_b_prime", "Kinetix.Quantum.Workloads.ChshAPrimeBPrime()"),
)


@dataclass(frozen=True)
class PreviewQuantumQuoteCommand:
    workload_type: WorkloadType
    execution_target: ExecutionTarget
    backend_class_id: str
    shots: int
    max_millicredits_limit: int
    anonymized_payload_json: str = "{}"


@dataclass(frozen=True)
class QuantumQuotePreview:
    workload_type: WorkloadType
    execution_target: ExecutionTarget
    backend_class_id: str
    shots: int
    circuits_count: int
    quoted_millicredits: int
    plan_name: str
    priority_name: str
    window_remaining_millicredits: int
    max_millicredits_per_job: int
    within_budget: bool
    reason: str


class PreviewQuantumQuoteUseCase:
    def __init__(
        self,
        budget_repo: BudgetLedgerRepositoryPort,
        local_simulator: LocalSimulatorPort,
        qpu_client: QpuClientPort,
        clock: ClockPort,
        max_local_sim_qubits: int = 16,
    ) -> None:
        self._budget_repo = budget_repo
        self._local_simulator = local_simulator
        self._qpu_client = qpu_client
        self._clock = clock
        self._max_local_sim_qubits = max_local_sim_qubits

    def execute(self, command: PreviewQuantumQuoteCommand) -> QuantumQuotePreview:
        if command.shots <= 0:
            raise ValueError("shots must be positive")
        window = self._budget_repo.get_or_create_active_window(self._clock.now())
        circuit_specs = self._plan_circuits(
            command.workload_type,
            command.anonymized_payload_json,
        )
        circuits_count = len(circuit_specs)
        if command.execution_target == ExecutionTarget.LOCAL_SIM:
            return QuantumQuotePreview(
                workload_type=command.workload_type,
                execution_target=command.execution_target,
                backend_class_id="local:qdk",
                shots=command.shots,
                circuits_count=circuits_count,
                quoted_millicredits=0,
                plan_name="LOCAL_SIM",
                priority_name="LOCAL",
                window_remaining_millicredits=window.millicredits_remaining,
                max_millicredits_per_job=window.max_millicredits_per_job,
                within_budget=True,
                reason="Local simulation consumes zero Spark credits",
            )

        backend_id = command.backend_class_id.strip()
        if not backend_id:
            raise ValueError("backend_class_id is required for REAL_QPU quote preview")

        compiled_specs: List[Tuple[str, CompiledCircuitBundle]] = []
        for label, entrypoint in circuit_specs:
            try:
                bundle = self._local_simulator.compile_entrypoint(
                    entrypoint=entrypoint,
                    version=OpenQasmVersion.V2_0,
                )
            except QuantumDomainError:
                raise
            except Exception as exc:
                raise QuantumDomainError(
                    f"Failed to compile circuit {label} for quote preview: {exc}"
                ) from exc
            compiled_specs.append((label, bundle))

        quotes: List[QpuQuote] = []
        for label, bundle in compiled_specs:
            try:
                quote = self._qpu_client.prepare_and_quote(
                    job_name=f"kinetix-quote-{command.workload_type.value.lower()}-{label}",
                    backend_class_id=backend_id,
                    qasm=bundle.qasm,
                    shots=command.shots,
                )
            except QpuUnavailableError:
                raise
            except Exception as exc:
                raise QpuUnavailableError(str(exc)) from exc
            quotes.append(quote)

        total_quoted = sum(item.quoted_millicredits for item in quotes)
        first_quote = quotes[0]

        if command.max_millicredits_limit <= 0:
            within_budget = False
            reason = "REAL_QPU execution requires positive maxMillicreditsLimit"
        elif command.max_millicredits_limit > window.max_millicredits_per_job:
            within_budget = False
            reason = "Requested maxMillicreditsLimit exceeds service per-job Spark credit ceiling"
        elif command.max_millicredits_limit > window.millicredits_remaining:
            within_budget = False
            reason = "Requested maxMillicreditsLimit exceeds remaining 90-day Spark credit balance"
        elif total_quoted > command.max_millicredits_limit:
            within_budget = False
            reason = "Quote exceeds requested maxMillicreditsLimit"
        else:
            within_budget = True
            reason = "Quote is within active 90-day budget window and per-job cap"

        return QuantumQuotePreview(
            workload_type=command.workload_type,
            execution_target=command.execution_target,
            backend_class_id=backend_id,
            shots=command.shots,
            circuits_count=circuits_count,
            quoted_millicredits=total_quoted,
            plan_name=first_quote.plan_name,
            priority_name=first_quote.priority_name,
            window_remaining_millicredits=window.millicredits_remaining,
            max_millicredits_per_job=window.max_millicredits_per_job,
            within_budget=within_budget,
            reason=reason,
        )

    def _plan_circuits(
        self,
        workload_type: WorkloadType,
        payload_json: str,
    ) -> List[Tuple[str, str]]:
        if workload_type is WorkloadType.CALIBRATION_PROBE:
            options = CalibrationProbeOptions.from_payload_json(payload_json)
            specs: List[Tuple[str, str]] = [("bell", _BELL_EP)]
            if options.include_ghz4:
                specs.append(("ghz4", _GHZ4_EP))
            specs.extend(_CHSH_ENTRYPOINTS)
            return specs

        if workload_type is WorkloadType.FAIR_TIE_BREAKER:
            tie_options = FairTieBreakerOptions.from_payload_json(payload_json)
            num_bits = FairTieBreakerEvaluator().required_bits(
                tie_options.num_candidates,
                max_qubits=self._max_local_sim_qubits,
            )
            return [("tie", f"Kinetix.Quantum.Workloads.SampleUniformBits({num_bits})")]

        if workload_type is WorkloadType.GROVER_PROMO_SEARCH:
            problem = PromoStackProblem.from_payload_json(payload_json)
            if problem.num_promos > _MAX_GROVER_BASELINE_PROMOS:
                raise QuantumDomainError(
                    f"num_promos {problem.num_promos} exceeds classical baseline cap {_MAX_GROVER_BASELINE_PROMOS}"
                )
            evaluator = GroverPromoEvaluator()
            baseline = evaluator.solve_classical_baseline(problem)
            iterations = (
                problem.iterations
                if problem.iterations is not None
                else baseline.optimal_iterations
            )
            return [("grover", evaluator.build_qsharp_entrypoint(problem, iterations))]

        if workload_type is WorkloadType.WAREHOUSE_WAVE_QAOA:
            wave_problem = WarehouseWaveProblem.from_payload_json(payload_json)
            hamiltonian = wave_problem.to_ising_hamiltonian()
            gammas = tuple(0.5 for _ in range(wave_problem.depth_p))
            betas = tuple(0.25 for _ in range(wave_problem.depth_p))
            return [("warehouse", hamiltonian.build_qsharp_entrypoint(gammas, betas))]

        matching_problem = MatchingDispatchProblem.from_payload_json(payload_json)
        matching_hamiltonian = matching_problem.to_ising_hamiltonian()
        m_gammas = tuple(0.5 for _ in range(matching_problem.depth_p))
        m_betas = tuple(0.25 for _ in range(matching_problem.depth_p))
        return [
            ("matching", matching_hamiltonian.build_qsharp_entrypoint(m_gammas, m_betas))
        ]
