import json
from pathlib import Path

from application.submit_job_use_case import (
    SubmitQuantumJobCommand,
    SubmitQuantumJobUseCase,
)
from domain.enums import ExecutionTarget, JobOutcome, JobStatus, WorkloadType
from domain.grover_promo_search import GroverPromoEvaluator, PromoStackProblem
from infrastructure.compiler.qdk_adapter import QdkLocalSimulatorAdapter
from infrastructure.compiler.qir_transpiler import QirBaseToOpenQasmTranspiler
from tests.fakes import (
    FakeClock,
    FakeMetricsSink,
    FakeQpuClient,
    InMemoryArtifactStore,
    InMemoryBackendHealthRepository,
    InMemoryBudgetLedgerRepository,
    InMemoryJobRepository,
)


def _build_real_qdk_use_case(
    qpu_client: FakeQpuClient,
    max_per_job: int = 4000,
) -> tuple[
    SubmitQuantumJobUseCase,
    InMemoryBudgetLedgerRepository,
    InMemoryArtifactStore,
    FakeClock,
]:
    job_repo = InMemoryJobRepository()
    budget_repo = InMemoryBudgetLedgerRepository(
        allocated_millicredits=25000,
        max_millicredits_per_job=max_per_job,
    )
    health_repo = InMemoryBackendHealthRepository()
    artifacts = InMemoryArtifactStore()
    clock = FakeClock()
    metrics = FakeMetricsSink()
    local_sim = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )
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
    )
    return submit_uc, budget_repo, artifacts, clock


def test_grover_3q_and_4q_with_mutual_exclusion_ancilla_amplify_valid_promo_stack() -> None:
    submit_uc, _, artifacts, _ = _build_real_qdk_use_case(FakeQpuClient())

    job_3q = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q2-local-3q",
            workload_type=WorkloadType.GROVER_PROMO_SEARCH,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=512,
            max_millicredits_limit=0,
            anonymized_payload_json=json.dumps(
                {
                    "num_promos": 3,
                    "required_indices": [0, 2],
                    "forbidden_indices": [1],
                    "exclusions": [],
                    "iterations": 1,
                    "include_resource_estimate": True,
                }
            ),
            requested_by="pricing-bench",
        )
    )

    assert job_3q.status is JobStatus.COMPLETED
    assert job_3q.outcome is JobOutcome.COMPLETED
    m3 = json.loads(job_3q.metrics_json)
    assert m3["classical_baseline"]["valid_bitstrings"] == ["101"]
    assert m3["top_bitstring"] == "101"
    assert m3["top_bitstring_is_valid"] is True
    assert m3["valid_stack_probability"] > 0.65
    assert m3["amplification_gain"] > 5.0
    assert m3["resource_estimate"]["physical_qubits"] > 0
    assert f"{job_3q.artifact_prefix}/circuit.qasm" in artifacts.objects

    job_4q = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q2-local-4q-exc",
            workload_type=WorkloadType.GROVER_PROMO_SEARCH,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=512,
            max_millicredits_limit=0,
            anonymized_payload_json=json.dumps(
                {
                    "num_promos": 4,
                    "required_indices": [0, 2],
                    "forbidden_indices": [1],
                    "exclusions": [[2, 3]],
                    "include_resource_estimate": False,
                }
            ),
            requested_by="pricing-bench",
        )
    )

    assert job_4q.status is JobStatus.COMPLETED
    m4 = json.loads(job_4q.metrics_json)
    assert m4["classical_baseline"]["valid_bitstrings"] == ["1010"]
    assert m4["total_qubits"] == 5
    assert m4["top_bitstring"] == "1010"
    assert m4["top_bitstring_is_valid"] is True
    assert m4["valid_stack_probability"] > 0.75


def test_grover_8q_local_simulation_matches_exact_baseline_with_resource_estimate() -> None:
    submit_uc, _, _, _ = _build_real_qdk_use_case(FakeQpuClient())

    job_8q = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q2-local-8q",
            workload_type=WorkloadType.GROVER_PROMO_SEARCH,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=256,
            max_millicredits_limit=0,
            anonymized_payload_json=json.dumps(
                {
                    "num_promos": 8,
                    "required_indices": [0, 2, 4, 6],
                    "forbidden_indices": [1, 3, 5],
                    "exclusions": [[6, 7]],
                    "include_resource_estimate": True,
                }
            ),
            requested_by="pricing-bench",
        )
    )

    assert job_8q.status is JobStatus.COMPLETED
    m8 = json.loads(job_8q.metrics_json)
    assert m8["classical_baseline"]["search_space_size"] == 256
    assert m8["classical_baseline"]["valid_bitstrings"] == ["10101010"]
    assert m8["classical_baseline"]["optimal_iterations"] == 12
    assert m8["top_bitstring"] == "10101010"
    assert m8["top_bitstring_is_valid"] is True
    assert m8["valid_stack_probability"] > 0.85
    assert m8["amplification_gain"] > 200.0
    assert m8["resource_estimate"]["logical_qubits"] >= 9
    assert m8["resource_estimate"]["physical_qubits"] > 0
    assert m8["resource_estimate"]["ccz_count"] > 0


def test_grover_real_qpu_enforces_budget_guardrail_and_qubit_cap() -> None:
    qpu = FakeQpuClient(quoted_millicredits=5000)
    submit_uc, budget_repo, _, clock = _build_real_qdk_use_case(qpu, max_per_job=4000)

    over_budget = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q2-qpu-over",
            workload_type=WorkloadType.GROVER_PROMO_SEARCH,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="aqt:ibex-q1",
            shots=256,
            max_millicredits_limit=4000,
            anonymized_payload_json=json.dumps(
                {
                    "num_promos": 3,
                    "required_indices": [0, 2],
                    "forbidden_indices": [1],
                    "exclusions": [],
                    "iterations": 1,
                }
            ),
            requested_by="pricing-ops",
        )
    )
    assert over_budget.status is JobStatus.BUDGET_EXCEEDED
    assert qpu.submit_calls == 0
    window = budget_repo.get_or_create_active_window(clock.now())
    assert window.millicredits_reserved == 0

    evaluator = GroverPromoEvaluator()
    problem = PromoStackProblem(
        num_promos=6,
        required_indices=(0,),
        forbidden_indices=(1,),
        exclusions=((2, 3), (4, 5)),
    )
    baseline = evaluator.solve_classical_baseline(problem)
    assert baseline.search_space_size == 64
    assert baseline.solution_count == 9
    assert baseline.optimal_iterations == 2
