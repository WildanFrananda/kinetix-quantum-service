import json
from pathlib import Path

from application.submit_job_use_case import (
    SubmitQuantumJobCommand,
    SubmitQuantumJobUseCase,
)
from domain.enums import ExecutionTarget, JobOutcome, JobStatus, WorkloadType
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


def _build_qaoa_harness(
    qpu_client: FakeQpuClient,
    max_per_job: int = 4000,
) -> tuple[
    SubmitQuantumJobUseCase,
    InMemoryFrozenAngleRepository,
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
    frozen_repo = InMemoryFrozenAngleRepository()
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
        frozen_angle_repo=frozen_repo,
        qaoa_optimizer=ScipyQaoaWarmStartOptimizer(),
    )
    return submit_uc, frozen_repo, budget_repo, artifacts, clock


def test_warehouse_wave_6q_qaoa_p1_and_p2_converge_and_reuse_frozen_angles() -> None:
    submit_uc, frozen_repo, _, artifacts, _ = _build_qaoa_harness(FakeQpuClient())

    p1_payload = {
        "tasks": [
            {"task_index": 0, "zone_id": 0, "urgency_bias": 0.6},
            {"task_index": 1, "zone_id": 0, "urgency_bias": 0.4},
            {"task_index": 2, "zone_id": 1, "urgency_bias": 0.1},
            {"task_index": 3, "zone_id": 1, "urgency_bias": 0.2},
            {"task_index": 4, "zone_id": 2, "urgency_bias": 0.0},
            {"task_index": 5, "zone_id": 2, "urgency_bias": 0.0},
        ],
        "same_zone_affinity": 1.5,
        "balance_penalty": 0.35,
        "depth_p": 1,
        "workload_key": "wh-6q-lattice",
        "coupling_edges": [[0, 1], [0, 3], [1, 4], [2, 3], [3, 4], [4, 5]],
        "reuse_frozen_angles": True,
    }

    job_p1 = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q3-local-6q-p1",
            workload_type=WorkloadType.WAREHOUSE_WAVE_QAOA,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=512,
            max_millicredits_limit=0,
            anonymized_payload_json=json.dumps(p1_payload),
            requested_by="warehouse-planner",
        )
    )

    assert job_p1.status is JobStatus.COMPLETED
    assert job_p1.outcome is JobOutcome.COMPLETED
    m1 = json.loads(job_p1.metrics_json)
    assert m1["reused_frozen_angles"] is False
    assert m1["approximation_ratio"] > 0.70
    assert m1["best_shot_ratio"] == 1.0
    assert m1["optimizer_evaluations"] > 0
    assert f"{job_p1.artifact_prefix}/circuit.qasm" in artifacts.objects

    stored = frozen_repo.get_latest("wh-6q-lattice", 1)
    assert stored is not None
    assert len(stored.gammas) == 1

    job_reused = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q3-local-6q-p1-reused",
            workload_type=WorkloadType.WAREHOUSE_WAVE_QAOA,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=512,
            max_millicredits_limit=0,
            anonymized_payload_json=json.dumps(p1_payload),
            requested_by="warehouse-planner",
        )
    )
    m_reused = json.loads(job_reused.metrics_json)
    assert m_reused["reused_frozen_angles"] is True
    assert m_reused["optimizer_evaluations"] == 0
    assert m_reused["gammas"] == m1["gammas"]
    assert m_reused["betas"] == m1["betas"]

    p2_payload = {**p1_payload, "depth_p": 2}
    job_p2 = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q3-local-6q-p2",
            workload_type=WorkloadType.WAREHOUSE_WAVE_QAOA,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=512,
            max_millicredits_limit=0,
            anonymized_payload_json=json.dumps(p2_payload),
            requested_by="warehouse-planner",
        )
    )
    m2 = json.loads(job_p2.metrics_json)
    assert m2["approximation_ratio"] > 0.80
    assert m2["best_shot_ratio"] == 1.0


def test_warehouse_wave_10q_qaoa_converges_and_real_qpu_enforces_budget() -> None:
    qpu = FakeQpuClient(quoted_millicredits=5000)
    submit_uc, _, budget_repo, _, clock = _build_qaoa_harness(qpu, max_per_job=2000)

    tasks_10 = [
        {"task_index": i, "zone_id": i // 2, "urgency_bias": 0.4 if i < 3 else 0.0}
        for i in range(10)
    ]
    job_10q = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q3-local-10q",
            workload_type=WorkloadType.WAREHOUSE_WAVE_QAOA,
            execution_target=ExecutionTarget.LOCAL_SIM,
            backend_class_id="",
            shots=256,
            max_millicredits_limit=0,
            anonymized_payload_json=json.dumps(
                {
                    "tasks": tasks_10,
                    "same_zone_affinity": 1.6,
                    "balance_penalty": 0.25,
                    "depth_p": 1,
                    "workload_key": "wh-10q-full",
                }
            ),
            requested_by="warehouse-planner",
        )
    )
    assert job_10q.status is JobStatus.COMPLETED
    m10 = json.loads(job_10q.metrics_json)
    assert m10["num_tasks"] == 10
    assert m10["approximation_ratio"] > 0.65
    assert m10["best_shot_ratio"] > 0.90

    over_budget = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key="q3-qpu-over",
            workload_type=WorkloadType.WAREHOUSE_WAVE_QAOA,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id="iqm:garnet",
            shots=256,
            max_millicredits_limit=2000,
            anonymized_payload_json="{}",
            requested_by="warehouse-ops",
        )
    )
    assert over_budget.status is JobStatus.BUDGET_EXCEEDED
    assert qpu.submit_calls == 0
    window = budget_repo.get_or_create_active_window(clock.now())
    assert window.millicredits_reserved == 0
