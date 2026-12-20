import argparse
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from application.ports.artifact_store import ArtifactStorePort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.frozen_angle_repository import FrozenAngleRepositoryPort
from application.ports.job_repository import JobRepositoryPort
from application.ports.metrics_sink import MetricsSinkPort
from application.run_matching_dispatch_qaoa_use_case import (
    RunMatchingDispatchQaoaUseCase,
)
from application.submit_job_use_case import (
    SubmitQuantumJobCommand,
    SubmitQuantumJobUseCase,
)
from domain.backend_health import BackendHealthRecord
from domain.budget_ledger import BudgetLedgerWindow
from domain.enums import (
    ExecutionTarget,
    JobOutcome,
    JobStatus,
    OpenQasmVersion,
    WorkloadType,
)
from domain.frozen_angles import FrozenQaoaAngles
from domain.matching_dispatch import MatchingDispatchEvaluator, MatchingDispatchProblem
from domain.quantum_job import QuantumJob
from infrastructure.clock.utc_clock import UtcClock
from infrastructure.compiler.qdk_adapter import QdkLocalSimulatorAdapter
from infrastructure.compiler.qir_transpiler import QirBaseToOpenQasmTranspiler
from infrastructure.compiler.scipy_qaoa_optimizer import ScipyQaoaWarmStartOptimizer
from infrastructure.qpu.openquantum_adapter import OpenQuantumQpuAdapter


class _LocalArtifactStore(ArtifactStorePort):
    def __init__(self, root: Path) -> None:
        self._root = root

    def put_text(self, key: str, content: str, content_type: str) -> str:
        target = self._root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return str(target)

    def get_text(self, key: str) -> str:
        return (self._root / key).read_text(encoding="utf-8")

    def list_keys(self, prefix: str) -> List[str]:
        base = self._root
        if not base.exists():
            return []
        keys: List[str] = []
        for path in base.rglob("*"):
            if path.is_file():
                rel = path.relative_to(base).as_posix()
                if rel.startswith(prefix):
                    keys.append(rel)
        return sorted(keys)


class _MemoryJobs(JobRepositoryPort):
    def __init__(self) -> None:
        self._items: Dict[str, QuantumJob] = {}

    def save(self, job: QuantumJob) -> None:
        self._items[job.job_id] = job

    def get_by_id(self, job_id: str) -> Optional[QuantumJob]:
        return self._items.get(job_id)

    def get_by_idempotency_key(self, idempotency_key: str) -> Optional[QuantumJob]:
        for item in self._items.values():
            if item.idempotency_key == idempotency_key:
                return item
        return None

    def list_jobs(
        self,
        limit: int,
        workload_type: Optional[WorkloadType] = None,
        status: Optional[JobStatus] = None,
    ) -> List[QuantumJob]:
        return list(self._items.values())[:limit]


class _MemoryBudget(BudgetLedgerRepositoryPort):
    def __init__(self, allocated: int, max_per_job: int) -> None:
        self._allocated = allocated
        self._max_per_job = max_per_job
        self._window: Optional[BudgetLedgerWindow] = None

    def get_or_create_active_window(self, now: datetime) -> BudgetLedgerWindow:
        if self._window is None:
            self._window = BudgetLedgerWindow(
                window_id="g5-live-window",
                window_start=now,
                window_end=now + timedelta(days=90),
                millicredits_allocated=self._allocated,
                millicredits_reserved=0,
                millicredits_spent=0,
                max_millicredits_per_job=self._max_per_job,
            )
        return self._window

    def reserve_millicredits(
        self,
        window_id: str,
        millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        window = self.get_or_create_active_window(now)
        self._window = window.reserve(millicredits)
        return self._window

    def commit_millicredits(
        self,
        window_id: str,
        reserved_millicredits: int,
        actual_spent_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        window = self.get_or_create_active_window(now)
        self._window = window.commit(reserved_millicredits, actual_spent_millicredits)
        return self._window

    def release_millicredits(
        self,
        window_id: str,
        reserved_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        window = self.get_or_create_active_window(now)
        self._window = window.release(reserved_millicredits)
        return self._window

    def refund_millicredits(
        self,
        window_id: str,
        spent_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        window = self.get_or_create_active_window(now)
        self._window = window.refund(spent_millicredits)
        return self._window


class _MemoryFrozenAngles(FrozenAngleRepositoryPort):
    def __init__(self) -> None:
        self._items: List[FrozenQaoaAngles] = []

    def save(self, angles: FrozenQaoaAngles) -> None:
        self._items.append(angles)

    def get_latest(
        self,
        workload_key: str,
        depth_p: int,
    ) -> Optional[FrozenQaoaAngles]:
        matches = [
            item
            for item in self._items
            if item.workload_key == workload_key and item.depth_p == depth_p
        ]
        return matches[-1] if matches else None


class _NoopMetrics(MetricsSinkPort):
    def record_job_outcome(
        self,
        workload_type: WorkloadType,
        execution_target: ExecutionTarget,
        backend_class_id: str,
        outcome: JobOutcome,
    ) -> None:
        return

    def record_local_sim_duration(
        self,
        workload_type: WorkloadType,
        duration_seconds: float,
    ) -> None:
        return

    def record_budget_window(self, window: BudgetLedgerWindow) -> None:
        return

    def record_backend_health(self, record: BackendHealthRecord) -> None:
        return


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(prog="run_q4_live_qpu")
    parser.add_argument("--backend", default="aqt:ibex-q1")
    parser.add_argument("--shots", type=int, default=200)
    parser.add_argument("--max-millicredits", type=int, default=4000)
    parser.add_argument("--local-benchmark", action="store_true")
    parser.add_argument("--quote-only", action="store_true")
    parser.add_argument("--collect-job-id", default="")
    args = parser.parse_args()

    local_sim = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )
    optimizer = ScipyQaoaWarmStartOptimizer()
    problem_3x3 = MatchingDispatchProblem.default_3x3_problem()
    hamiltonian_9q = problem_3x3.to_ising_hamiltonian()
    evaluator = MatchingDispatchEvaluator()

    if args.local_benchmark:
        warm_9q = optimizer.optimize(hamiltonian_9q, 1)
        ep_9q = hamiltonian_9q.build_qsharp_entrypoint(warm_9q.gammas, warm_9q.betas)
        sim_9q = local_sim.simulate_entrypoint(ep_9q, shots=1024)
        m_9q = evaluator.evaluate(
            problem_3x3,
            sim_9q.counts,
            warm_9q.gammas,
            warm_9q.betas,
            False,
        )

        problem_4x4 = MatchingDispatchProblem.default_4x4_problem()
        ham_16q = problem_4x4.to_ising_hamiltonian()
        warm_16q = optimizer.optimize(ham_16q, 1)
        ep_16q = ham_16q.build_qsharp_entrypoint(warm_16q.gammas, warm_16q.betas)
        sim_16q = local_sim.simulate_entrypoint(ep_16q, shots=1024)
        m_16q = evaluator.evaluate(
            problem_4x4,
            sim_16q.counts,
            warm_16q.gammas,
            warm_16q.betas,
            False,
        )

        dummy_client = OpenQuantumQpuAdapter("unused", "unused", "opt:oth")
        uc = RunMatchingDispatchQaoaUseCase(
            job_repo=_MemoryJobs(),
            budget_repo=_MemoryBudget(11000, 4000),
            frozen_angle_repo=_MemoryFrozenAngles(),
            artifact_store=_LocalArtifactStore(Path("artifacts/g5_live")),
            local_simulator=local_sim,
            qaoa_optimizer=optimizer,
            qpu_client=dummy_client,
            clock=UtcClock(),
            metrics=_NoopMetrics(),
            max_local_sim_qubits=16,
        )
        sweep = uc.run_lambda_sensitivity_sweep(
            base_problem=problem_3x3,
            lambda_values=[0.5, 1.0, 2.0, 4.0],
            shots=512,
        )
        print(
            json.dumps(
                {
                    "benchmark_3x3_9q": m_9q.to_dict(),
                    "benchmark_4x4_16q": m_16q.to_dict(),
                    "lambda_sweep_3x3": sweep,
                },
                indent=2,
            )
        )
        return 0

    client_id = _require_env("OPENQUANTUM_CLIENT_ID")
    client_secret = _require_env("OPENQUANTUM_CLIENT_SECRET")
    subcategory = os.environ.get("OPENQUANTUM_JOB_SUBCATEGORY_ID", "opt:oth").strip()
    qpu_client = OpenQuantumQpuAdapter(
        client_id=client_id,
        client_secret=client_secret,
        job_subcategory_id=subcategory,
    )

    warm = optimizer.optimize(hamiltonian_9q, 1)
    entrypoint = hamiltonian_9q.build_qsharp_entrypoint(warm.gammas, warm.betas)

    if args.collect_job_id:
        found = qpu_client.wait_for_completion(args.collect_job_id, timeout_seconds=120)
        if found.counts is None:
            raise RuntimeError("Empty counts returned")
        metrics = evaluator.evaluate(
            problem_3x3,
            found.counts,
            warm.gammas,
            warm.betas,
            False,
        )
        summary: Dict[str, object] = {
            "openquantum_job_id": found.openquantum_job_id,
            "backend_class_id": args.backend,
            "metrics": metrics.to_dict(),
        }
        store = _LocalArtifactStore(Path("artifacts/g5_live"))
        store.put_text(
            f"jobs/{found.openquantum_job_id}/result.json",
            json.dumps(summary, indent=2),
            "application/json",
        )
        if found.calibration_json is not None:
            store.put_text(
                f"jobs/{found.openquantum_job_id}/calibration.json",
                found.calibration_json,
                "application/json",
            )
        print(json.dumps(summary, indent=2))
        return 0

    if args.quote_only:
        bundle = local_sim.compile_entrypoint(entrypoint, OpenQasmVersion.V2_0)
        quote = qpu_client.prepare_and_quote(
            job_name="kinetix-g5-matching-9q-quote",
            backend_class_id=args.backend,
            qasm=bundle.qasm,
            shots=args.shots,
        )
        print(
            json.dumps(
                {
                    "backend": args.backend,
                    "shots": args.shots,
                    "num_qubits": bundle.num_qubits,
                    "gate_count": bundle.gate_count,
                    "quoted_millicredits": quote.quoted_millicredits,
                    "within_budget": quote.quoted_millicredits <= args.max_millicredits,
                },
                indent=2,
            )
        )
        return 0

    submit_uc = SubmitQuantumJobUseCase(
        job_repo=_MemoryJobs(),
        budget_repo=_MemoryBudget(allocated=11000, max_per_job=args.max_millicredits),
        artifact_store=_LocalArtifactStore(Path("artifacts/g5_live")),
        local_simulator=local_sim,
        qpu_client=qpu_client,
        clock=UtcClock(),
        metrics=_NoopMetrics(),
        max_local_sim_qubits=16,
        frozen_angle_repo=_MemoryFrozenAngles(),
        qaoa_optimizer=optimizer,
    )
    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key=f"g5-live-matching-9q-{args.backend}",
            workload_type=WorkloadType.MATCHING_DISPATCH_QAOA,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id=args.backend,
            shots=args.shots,
            max_millicredits_limit=args.max_millicredits,
            anonymized_payload_json="{}",
            requested_by="g5-live-gate",
        )
    )
    print(
        json.dumps(
            {
                "job_id": job.job_id,
                "openquantum_job_id": job.openquantum_job_id,
                "status": job.status.value,
                "outcome": job.outcome.value,
                "backend_class_id": job.backend_class_id,
                "quoted_millicredits": job.quoted_millicredits,
                "spent_millicredits": job.spent_millicredits,
                "metrics": json.loads(job.metrics_json),
                "error_code": job.error_code,
                "error_message": job.error_message,
            },
            indent=2,
        )
    )
    return 0 if job.status is JobStatus.COMPLETED else 1


if __name__ == "__main__":
    raise SystemExit(main())
