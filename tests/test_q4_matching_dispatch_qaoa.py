import json
import math
from pathlib import Path

from application.run_matching_dispatch_qaoa_use_case import (
    RunMatchingDispatchQaoaUseCase,
)
from application.submit_job_use_case import (
    SubmitQuantumJobCommand,
    SubmitQuantumJobUseCase,
)
from domain.enums import ExecutionTarget, JobOutcome, JobStatus, WorkloadType
from domain.matching_dispatch import MatchingDispatchEvaluator, MatchingDispatchProblem
from infrastructure.compiler.qdk_adapter import QdkLocalSimulatorAdapter
from infrastructure.compiler.qir_transpiler import QirBaseToOpenQasmTranspiler
from infrastructure.compiler.scipy_qaoa_optimizer import ScipyQaoaWarmStartOptimizer
from tests.fakes import (
    FakeClock,
    FakeMetricsSink,
    FakeQpuClient,
    InMemoryArtifactStore,
    InMemoryBackendHealthRepository,
    InMemoryBudgetLedgerRepository,
    InMemoryFrozenAngleRepository,
    InMemoryJobRepository,
)


def _build_matching_harness(
    qpu_client: FakeQpuClient,
    max_per_job: int = 4000,
) -> tuple[
    SubmitQuantumJobUseCase,
    RunMatchingDispatchQaoaUseCase,
    InMemoryBudgetLedgerRepository,
    FakeClock,
]:
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository(
        allocated_millicredits=25000,
        max_millicredits_per_job=max_per_job,
    )
    health_repo = InMemoryBackendHealthRepository()
    frozen_repo = InMemoryFrozenAngleRepository()
    artifacts = InMemoryArtifactStore()
    clock = FakeClock()
    metrics = FakeMetricsSink()
    local_sim = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )
    optimizer = ScipyQaoaWarmStartOptimizer()
    submit_uc = SubmitQuantumJobUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        artifact_store=artifacts,
        local_simulator=local_sim,
        qpu_client=qpu_client,
        clock=clock,
        metrics=metrics,
        max_local_sim_qubits=16,
        health_repo=health_repo,
        frozen_angle_repo=frozen_repo,
        qaoa_optimizer=optimizer,
    )
    matching_uc = RunMatchingDispatchQaoaUseCase(
        job_repo=job_repo,
        budget_repo=budget_repo,
        frozen_angle_repo=frozen_repo,
        artifact_store=artifacts,
        local_simulator=local_sim,
        qaoa_optimizer=optimizer,
        qpu_client=qpu_client,
        clock=clock,
        metrics=metrics,
        max_local_sim_qubits=16,
    )
    return submit_uc, matching_uc, budget_repo, clock


def test_qubo_to_ising_algebraic_reduction_is_exact_for_all_512_states() -> None:
    problem = MatchingDispatchProblem.default_3x3_problem()
    qubo = problem.to_qubo()
    ising = qubo.to_ising_hamiltonian()

    for mask in range(1 << 9):
        bitstring = format(mask, "09b")
        q_val = qubo.evaluate_bitstring(bitstring)
        i_val = ising.energy_of_bitstring(bitstring)
        assert math.isclose(q_val, i_val, rel_tol=1e-11, abs_tol=1e-11)

    evaluator = MatchingDispatchEvaluator()
    greedy = evaluator.solve_greedy_fifo(problem)
    exact = evaluator.solve_hungarian_exact(problem)
    assert exact.total_distance_km < greedy.total_distance_km


def test_matching_3x3_9q_qaoa_beats_greedy_fifo_and_runs_lambda_sweep() -> None:
    submit_uc, matching_uc, _, _ = _build_matching_harness(FakeQpuClient())

    job_9q = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q4-local-3x3",
            workload_type=WorkloadType.MATCHING_DISPATCH_QAOA,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=512,
            max_millicredits_limit=0,
            anonymized_payload_json="{}",
            requested_by="matching-bench",
        )
    )

    assert job_9q.status is JobStatus.COMPLETED
    assert job_9q.outcome is JobOutcome.COMPLETED
    m9 = json.loads(job_9q.metrics_json)
    assert m9["num_qubits"] == 9
    assert m9["feasible_shots"] > 0
    assert m9["feasible_solution_rate"] > 0.0
    assert m9["best_feasible_qaoa"] is not None
    assert (
        m9["best_feasible_qaoa"]["total_distance_km"]
        <= m9["greedy_fifo"]["total_distance_km"] + 1e-9
    )

    sweep = matching_uc.run_lambda_sensitivity_sweep(
        base_problem=MatchingDispatchProblem.default_3x3_problem(),
        lambda_values=[0.5, 2.0, 4.0],
        shots=256,
    )
    assert len(sweep) == 3
    assert all("feasible_solution_rate" in row for row in sweep)


def test_matching_4x4_16q_qaoa_runs_at_max_local_sim_ceiling_and_qpu_budget_guards() -> None:
    qpu = FakeQpuClient(quoted_millicredits=6000)
    submit_uc, _, budget_repo, clock = _build_matching_harness(qpu, max_per_job=4000)

    p4 = MatchingDispatchProblem.default_4x4_problem()
    payload_4x4 = json.dumps(
        {
            "orders": [
                {
                    "order_index": o.order_index,
                    "weight_kg": o.weight_kg,
                    "pickup_lat": o.pickup_lat,
                    "pickup_lon": o.pickup_lon,
                }
                for o in p4.orders
            ],
            "couriers": [
                {
                    "courier_index": c.courier_index,
                    "capacity_kg": c.capacity_kg,
                    "current_lat": c.current_lat,
                    "current_lon": c.current_lon,
                }
                for c in p4.couriers
            ],
            "lambda_order": 2.0,
            "lambda_courier": 2.0,
            "lambda_capacity": 3.0,
            "depth_p": 1,
            "workload_key": "matching-dispatch-4x4",
        }
    )

    job_16q = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q4-local-4x4",
            workload_type=WorkloadType.MATCHING_DISPATCH_QAOA,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=256,
            max_millicredits_limit=0,
            anonymized_payload_json=payload_4x4,
            requested_by="matching-bench",
        )
    )

    assert job_16q.status is JobStatus.COMPLETED
    m16 = json.loads(job_16q.metrics_json)
    assert m16["num_qubits"] == 16
    assert m16["hungarian_exact"]["total_distance_km"] <= m16["greedy_fifo"]["total_distance_km"]

    over_budget = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q4-qpu-over",
            workload_type=WorkloadType.MATCHING_DISPATCH_QAOA,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="aqt:ibex-q1",
            shots=200,
            max_millicredits_limit=4000,
            anonymized_payload_json="{}",
            requested_by="matching-ops",
        )
    )
    assert over_budget.status is JobStatus.BUDGET_EXCEEDED
    assert qpu.submit_calls == 0
    window = budget_repo.get_or_create_active_window(clock.now())
    assert window.millicredits_reserved == 0
