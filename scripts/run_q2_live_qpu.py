import argparse
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from application.ports.artifact_store import ArtifactStorePort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.job_repository import JobRepositoryPort
from application.ports.metrics_sink import MetricsSinkPort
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
from domain.grover_promo_search import GroverPromoEvaluator, PromoStackProblem
from domain.quantum_job import QuantumJob
from infrastructure.clock.utc_clock import UtcClock
from infrastructure.compiler.qdk_adapter import QdkLocalSimulatorAdapter
from infrastructure.compiler.qir_transpiler import QirBaseToOpenQasmTranspiler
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
                window_id="g3-live-window",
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
    parser = argparse.ArgumentParser(prog="run_q2_live_qpu")
    parser.add_argument("--backend", default="aqt:ibex-q1")
    parser.add_argument("--shots", type=int, default=200)
    parser.add_argument("--max-millicredits", type=int, default=4000)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--quote-only", action="store_true")
    parser.add_argument("--collect-job-id", default="")
    args = parser.parse_args()

    payload_dict: Dict[str, object] = {
        "num_promos": 3,
        "required_indices": [0, 2],
        "forbidden_indices": [1],
        "exclusions": [],
        "iterations": args.iterations,
        "include_resource_estimate": True,
        "wait_for_qpu_result": True,
    }
    payload_json = json.dumps(payload_dict)

    local_sim = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )
    evaluator = GroverPromoEvaluator()
    problem = PromoStackProblem.from_payload_json(payload_json)
    baseline = evaluator.solve_classical_baseline(problem)
    entrypoint = evaluator.build_qsharp_entrypoint(problem, args.iterations)

    client_id = _require_env("OPENQUANTUM_CLIENT_ID")
    client_secret = _require_env("OPENQUANTUM_CLIENT_SECRET")
    subcategory = os.environ.get("OPENQUANTUM_JOB_SUBCATEGORY_ID", "opt:oth").strip()
    qpu_client = OpenQuantumQpuAdapter(
        client_id=client_id,
        client_secret=client_secret,
        job_subcategory_id=subcategory,
    )

    if args.collect_job_id:
        store = _LocalArtifactStore(Path("artifacts/g3_live"))
        collect_backend = str(args.backend)
        collect_iterations = int(args.iterations)
        collect_problem = problem
        collect_baseline = baseline
        collect_entrypoint = entrypoint
        meta_key = f"jobs/{args.collect_job_id}/submission_meta.json"
        meta_path = Path("artifacts/g3_live") / meta_key
        if meta_path.exists():
            loaded_meta = json.loads(store.get_text(meta_key))
            if isinstance(loaded_meta, dict):
                raw_backend = loaded_meta.get("backend_class_id")
                if isinstance(raw_backend, str) and raw_backend:
                    collect_backend = raw_backend
                raw_payload = loaded_meta.get("payload")
                if isinstance(raw_payload, dict):
                    collect_problem = PromoStackProblem.from_payload_json(
                        json.dumps(raw_payload)
                    )
                    collect_baseline = evaluator.solve_classical_baseline(collect_problem)
                raw_iters = loaded_meta.get("iterations")
                if isinstance(raw_iters, int) and raw_iters >= 0:
                    collect_iterations = raw_iters
                collect_entrypoint = evaluator.build_qsharp_entrypoint(
                    collect_problem,
                    collect_iterations,
                )
        found = qpu_client.wait_for_completion(args.collect_job_id, timeout_seconds=120)
        if found.counts is None or sum(found.counts.values()) <= 0:
            raise RuntimeError("Empty counts returned")
        est = local_sim.estimate_resources(collect_entrypoint)
        metrics = evaluator.evaluate(
            problem=collect_problem,
            baseline=collect_baseline,
            iterations=collect_iterations,
            counts=found.counts,
            resource_estimate=est,
        )
        summary: Dict[str, object] = {
            "openquantum_job_id": found.openquantum_job_id,
            "backend_class_id": collect_backend,
            "iterations": collect_iterations,
            "metrics": metrics.to_dict(),
        }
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
            job_name="kinetix-g3-grover-3q-quote",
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
                    "plan_name": quote.plan_name,
                    "priority_name": quote.priority_name,
                    "within_budget": quote.quoted_millicredits <= args.max_millicredits,
                },
                indent=2,
            )
        )
        return 0

    artifact_store = _LocalArtifactStore(Path("artifacts/g3_live"))
    submit_uc = SubmitQuantumJobUseCase(
        job_repo=_MemoryJobs(),
        budget_repo=_MemoryBudget(allocated=18000, max_per_job=args.max_millicredits),
        artifact_store=artifact_store,
        local_simulator=local_sim,
        qpu_client=qpu_client,
        clock=UtcClock(),
        metrics=_NoopMetrics(),
        max_local_sim_qubits=16,
    )
    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key=f"g3-live-grover-3q-{args.backend}-{args.iterations}",
            workload_type=WorkloadType.GROVER_PROMO_SEARCH,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id=args.backend,
            shots=args.shots,
            max_millicredits_limit=args.max_millicredits,
            anonymized_payload_json=payload_json,
            requested_by="g3-live-gate",
        )
    )
    if job.openquantum_job_id:
        artifact_store.put_text(
            f"jobs/{job.openquantum_job_id}/submission_meta.json",
            json.dumps(
                {
                    "job_id": job.job_id,
                    "openquantum_job_id": job.openquantum_job_id,
                    "backend_class_id": args.backend,
                    "shots": args.shots,
                    "iterations": args.iterations,
                    "payload": payload_dict,
                },
                indent=2,
            ),
            "application/json",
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
