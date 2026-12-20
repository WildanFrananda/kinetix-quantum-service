import argparse
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from application.ports.artifact_store import ArtifactStorePort
from application.ports.backend_health_repository import BackendHealthRepositoryPort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.job_repository import JobRepositoryPort
from application.ports.metrics_sink import MetricsSinkPort
from application.submit_job_use_case import (
    SubmitQuantumJobCommand,
    SubmitQuantumJobUseCase,
)
from domain.backend_health import BackendHealthRecord
from domain.budget_ledger import BudgetLedgerWindow
from domain.calibration_probe import CalibrationProbeEvaluator, ChshBasisCounts
from domain.enums import (
    ExecutionTarget,
    JobOutcome,
    JobStatus,
    OpenQasmVersion,
    WorkloadType,
)
from domain.quantum_job import QuantumJob
from infrastructure.clock.utc_clock import UtcClock
from infrastructure.compiler.qdk_adapter import QdkLocalSimulatorAdapter
from infrastructure.compiler.qir_transpiler import QirBaseToOpenQasmTranspiler
from infrastructure.qpu.openquantum_adapter import OpenQuantumQpuAdapter


class _LocalDirectoryArtifactStore(ArtifactStorePort):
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


class _InMemoryJobStore(JobRepositoryPort):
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


class _InMemoryBudgetStore(BudgetLedgerRepositoryPort):
    def __init__(self, allocated: int, max_per_job: int) -> None:
        self._allocated = allocated
        self._max_per_job = max_per_job
        self._window: Optional[BudgetLedgerWindow] = None

    def get_or_create_active_window(self, now: datetime) -> BudgetLedgerWindow:
        if self._window is None:
            self._window = BudgetLedgerWindow(
                window_id="g2-live-window",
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


class _InMemoryHealthStore(BackendHealthRepositoryPort):
    def __init__(self) -> None:
        self._records: Dict[str, BackendHealthRecord] = {}

    def upsert(self, record: BackendHealthRecord) -> None:
        self._records[record.backend_class_id] = record

    def list_all(self) -> List[BackendHealthRecord]:
        return list(self._records.values())


class _NoopMetricsSink(MetricsSinkPort):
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
    parser = argparse.ArgumentParser(prog="run_q1_live_qpu")
    parser.add_argument("--backend", default="iqm:garnet")
    parser.add_argument("--shots", type=int, default=256)
    parser.add_argument("--max-millicredits", type=int, default=6000)
    parser.add_argument("--quote-only", action="store_true")
    parser.add_argument("--collect-prefix", default="")
    parser.add_argument("--wait-timeout", type=int, default=600)
    args = parser.parse_args()

    client_id = _require_env("OPENQUANTUM_CLIENT_ID")
    client_secret = _require_env("OPENQUANTUM_CLIENT_SECRET")
    subcategory = os.environ.get("OPENQUANTUM_JOB_SUBCATEGORY_ID", "phys:oth").strip()

    local_sim = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )
    qpu_client = OpenQuantumQpuAdapter(
        client_id=client_id,
        client_secret=client_secret,
        job_subcategory_id=subcategory,
    )

    if args.collect_prefix:
        store = _LocalDirectoryArtifactStore(Path("artifacts/g2_live"))
        collect_shots = int(args.shots)
        collect_backend = str(args.backend)
        include_ghz4 = True
        meta_key = f"jobs/{args.collect_prefix}/submission_meta.json"
        meta_path = Path("artifacts/g2_live") / meta_key
        if meta_path.exists():
            loaded_meta = json.loads(store.get_text(meta_key))
            if isinstance(loaded_meta, dict):
                raw_shots = loaded_meta.get("shots")
                if isinstance(raw_shots, int) and raw_shots > 0:
                    collect_shots = raw_shots
                raw_backend = loaded_meta.get("backend_class_id")
                if isinstance(raw_backend, str) and raw_backend:
                    collect_backend = raw_backend
                include_ghz4 = bool(loaded_meta.get("include_ghz4", True))
        labels_list: List[str] = ["bell"]
        if include_ghz4:
            labels_list.append("ghz4")
        labels_list.extend(
            [
                "chsh_ab",
                "chsh_ab_prime",
                "chsh_a_prime_b",
                "chsh_a_prime_b_prime",
            ]
        )
        counts_by_label: Dict[str, Dict[str, int]] = {}
        oq_ids: Dict[str, str] = {}
        for label in labels_list:
            job_name = f"kinetix-{args.collect_prefix}-{label}"
            found = qpu_client.find_submitted_job_by_name(job_name)
            if found is None:
                raise RuntimeError(f"Submitted job not found on Open Quantum: {job_name}")
            oq_ids[label] = found.openquantum_job_id
            if found.status.lower() != "completed" or found.counts is None:
                found = qpu_client.wait_for_completion(
                    found.openquantum_job_id,
                    timeout_seconds=args.wait_timeout,
                )
            if found.counts is None or sum(found.counts.values()) <= 0:
                raise RuntimeError(f"Empty counts for job {found.openquantum_job_id}")
            counts_by_label[label] = found.counts
            if found.calibration_json is not None:
                store.put_text(
                    f"jobs/{args.collect_prefix}/{label}_calibration.json",
                    found.calibration_json,
                    "application/json",
                )
        evaluator = CalibrationProbeEvaluator()
        probe_metrics = evaluator.evaluate(
            bell_counts=counts_by_label["bell"],
            basis_counts=ChshBasisCounts(
                ab=counts_by_label["chsh_ab"],
                ab_prime=counts_by_label["chsh_ab_prime"],
                a_prime_b=counts_by_label["chsh_a_prime_b"],
                a_prime_b_prime=counts_by_label["chsh_a_prime_b_prime"],
            ),
            shots_per_circuit=collect_shots,
            ghz4_counts=counts_by_label["ghz4"] if include_ghz4 else None,
        )
        summary: Dict[str, object] = {
            "job_id": args.collect_prefix,
            "backend_class_id": collect_backend,
            "shots": collect_shots,
            "openquantum_job_ids": oq_ids,
            "metrics": probe_metrics.to_dict(),
            "counts": counts_by_label,
        }
        store.put_text(
            f"jobs/{args.collect_prefix}/result.json",
            json.dumps(summary, indent=2),
            "application/json",
        )
        print(json.dumps(summary, indent=2))
        return 0 if probe_metrics.violates_bell_inequality else 1

    if args.quote_only:
        specs: Tuple[Tuple[str, str], ...] = (
            ("bell", "Kinetix.Quantum.Workloads.BellProbe()"),
            ("ghz4", "Kinetix.Quantum.Workloads.Ghz4Probe()"),
            ("chsh_ab", "Kinetix.Quantum.Workloads.ChshAB()"),
            ("chsh_ab_prime", "Kinetix.Quantum.Workloads.ChshABPrime()"),
            ("chsh_a_prime_b", "Kinetix.Quantum.Workloads.ChshAPrimeB()"),
            ("chsh_a_prime_b_prime", "Kinetix.Quantum.Workloads.ChshAPrimeBPrime()"),
        )
        quotes: Dict[str, int] = {}
        for label, ep in specs:
            bundle = local_sim.compile_entrypoint(ep, OpenQasmVersion.V2_0)
            quote = qpu_client.prepare_and_quote(
                job_name=f"kinetix-g2-quote-{label}",
                backend_class_id=args.backend,
                qasm=bundle.qasm,
                shots=args.shots,
            )
            quotes[label] = quote.quoted_millicredits
        total = sum(quotes.values())
        print(
            json.dumps(
                {
                    "backend": args.backend,
                    "shots": args.shots,
                    "quotes_millicredits": quotes,
                    "total_millicredits": total,
                    "max_millicredits": args.max_millicredits,
                    "within_budget": total <= args.max_millicredits,
                },
                indent=2,
            )
        )
        return 0

    health_repo = _InMemoryHealthStore()
    budget_repo = _InMemoryBudgetStore(
        allocated=24000,
        max_per_job=args.max_millicredits,
    )
    artifact_store = _LocalDirectoryArtifactStore(Path("artifacts/g2_live"))
    submit_uc = SubmitQuantumJobUseCase(
        job_repo=_InMemoryJobStore(),
        budget_repo=budget_repo,
        artifact_store=artifact_store,
        local_simulator=local_sim,
        qpu_client=qpu_client,
        clock=UtcClock(),
        metrics=_NoopMetricsSink(),
        max_local_sim_qubits=16,
        health_repo=health_repo,
    )

    job = submit_uc.execute(
        SubmitQuantumJobCommand(
            idempotency_key=f"g2-live-q1-{args.backend}-{args.shots}",
            workload_type=WorkloadType.CALIBRATION_PROBE,
            execution_target=ExecutionTarget.REAL_QPU,
            backend_class_id=args.backend,
            shots=args.shots,
            max_millicredits_limit=args.max_millicredits,
            anonymized_payload_json='{"include_ghz4": true, "wait_for_qpu_result": true}',
            requested_by="g2-live-gate",
        )
    )
    artifact_store.put_text(
        f"jobs/{job.job_id}/submission_meta.json",
        json.dumps(
            {
                "job_id": job.job_id,
                "backend_class_id": args.backend,
                "shots": args.shots,
                "include_ghz4": True,
            },
            indent=2,
        ),
        "application/json",
    )
    print(
        json.dumps(
            {
                "job_id": job.job_id,
                "status": job.status.value,
                "outcome": job.outcome.value,
                "backend_class_id": job.backend_class_id,
                "quoted_millicredits": job.quoted_millicredits,
                "spent_millicredits": job.spent_millicredits,
                "artifact_prefix": job.artifact_prefix,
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
