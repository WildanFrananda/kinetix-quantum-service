from dataclasses import dataclass
from typing import Dict

from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.clock import ClockPort
from application.ports.local_simulator import LocalSimulatorPort
from application.ports.qpu_client import QpuClientPort
from domain.enums import ExecutionTarget, OpenQasmVersion, WorkloadType
from domain.errors import QpuUnavailableError

_PREVIEW_ENTRYPOINTS: Dict[WorkloadType, str] = {
    WorkloadType.CALIBRATION_PROBE: "Kinetix.Quantum.Workloads.BellProbe()",
    WorkloadType.FAIR_TIE_BREAKER: "Kinetix.Quantum.Workloads.SampleUniformBits(2)",
    WorkloadType.GROVER_PROMO_SEARCH: "Kinetix.Quantum.Workloads.RunPromoStackSearch(3, 5, 1)",
    WorkloadType.WAREHOUSE_WAVE_QAOA: "Kinetix.Quantum.Workloads.BellProbe()",
    WorkloadType.MATCHING_DISPATCH_QAOA: "Kinetix.Quantum.Workloads.BellProbe()",
}

_WORKLOAD_CIRCUIT_MULTIPLIER: Dict[WorkloadType, int] = {
    WorkloadType.CALIBRATION_PROBE: 6,
    WorkloadType.FAIR_TIE_BREAKER: 1,
    WorkloadType.GROVER_PROMO_SEARCH: 1,
    WorkloadType.WAREHOUSE_WAVE_QAOA: 1,
    WorkloadType.MATCHING_DISPATCH_QAOA: 1,
}


@dataclass(frozen=True)
class PreviewQuantumQuoteCommand:
    workload_type: WorkloadType
    execution_target: ExecutionTarget
    backend_class_id: str
    shots: int
    max_millicredits_limit: int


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
    ) -> None:
        self._budget_repo = budget_repo
        self._local_simulator = local_simulator
        self._qpu_client = qpu_client
        self._clock = clock

    def execute(self, command: PreviewQuantumQuoteCommand) -> QuantumQuotePreview:
        window = self._budget_repo.get_or_create_active_window(self._clock.now())
        circuits_count = _WORKLOAD_CIRCUIT_MULTIPLIER[command.workload_type]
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

        if not command.backend_class_id.strip():
            raise ValueError("backend_class_id is required for REAL_QPU quote preview")

        entrypoint = _PREVIEW_ENTRYPOINTS[command.workload_type]
        compiled = self._local_simulator.compile_entrypoint(
            entrypoint=entrypoint,
            version=OpenQasmVersion.V2_0,
        )
        try:
            quote = self._qpu_client.prepare_and_quote(
                job_name=f"kinetix-quote-{command.workload_type.value.lower()}",
                backend_class_id=command.backend_class_id.strip(),
                qasm=compiled.qasm,
                shots=command.shots,
            )
        except Exception as exc:
            raise QpuUnavailableError(str(exc)) from exc

        total_quoted = quote.quoted_millicredits * circuits_count
        effective_limit = (
            command.max_millicredits_limit
            if command.max_millicredits_limit > 0
            else window.max_millicredits_per_job
        )
        within_budget = (
            total_quoted <= window.millicredits_remaining
            and total_quoted <= window.max_millicredits_per_job
            and total_quoted <= effective_limit
        )
        if within_budget:
            reason = "Quote is within active 90-day budget window and per-job cap"
        elif total_quoted > window.millicredits_remaining:
            reason = "Quote exceeds remaining 90-day Spark credit balance"
        elif total_quoted > window.max_millicredits_per_job:
            reason = "Quote exceeds service per-job Spark credit ceiling"
        else:
            reason = "Quote exceeds requested maxMillicreditsLimit"

        return QuantumQuotePreview(
            workload_type=command.workload_type,
            execution_target=command.execution_target,
            backend_class_id=command.backend_class_id.strip(),
            shots=command.shots,
            circuits_count=circuits_count,
            quoted_millicredits=total_quoted,
            plan_name=quote.plan_name,
            priority_name=quote.priority_name,
            window_remaining_millicredits=window.millicredits_remaining,
            max_millicredits_per_job=window.max_millicredits_per_job,
            within_budget=within_budget,
            reason=reason,
        )
