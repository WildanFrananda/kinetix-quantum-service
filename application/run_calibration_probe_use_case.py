import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

from application.ports.artifact_store import ArtifactStorePort
from application.ports.backend_health_repository import BackendHealthRepositoryPort
from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from application.ports.clock import ClockPort
from application.ports.job_repository import JobRepositoryPort
from application.ports.local_simulator import (
    CompiledCircuitBundle,
    LocalSimulatorPort,
)
from application.ports.metrics_sink import MetricsSinkPort
from application.ports.qpu_client import QpuClientPort, QpuQuote
from domain.backend_health import BackendHealthRecord
from domain.calibration_probe import CalibrationProbeEvaluator, ChshBasisCounts
from domain.enums import (
    BackendHealthStatus,
    ExecutionTarget,
    JobOutcome,
    JobStatus,
    OpenQasmVersion,
    WorkloadType,
)
from domain.errors import (
    BudgetLimitExceededError,
    QpuUnavailableError,
    QuantumDomainError,
    SubmitUnknownError,
)
from domain.quantum_job import QuantumJob

_BELL_EP = "Kinetix.Quantum.Workloads.BellProbe()"
_GHZ4_EP = "Kinetix.Quantum.Workloads.Ghz4Probe()"
_CHSH_ENTRYPOINTS: Tuple[Tuple[str, str], ...] = (
    ("chsh_ab", "Kinetix.Quantum.Workloads.ChshAB()"),
    ("chsh_ab_prime", "Kinetix.Quantum.Workloads.ChshABPrime()"),
    ("chsh_a_prime_b", "Kinetix.Quantum.Workloads.ChshAPrimeB()"),
    ("chsh_a_prime_b_prime", "Kinetix.Quantum.Workloads.ChshAPrimeBPrime()"),
)
_TERMINAL_FAILURE_STATUSES = frozenset({"failed", "canceled", "cancelled"})


@dataclass(frozen=True)
class CalibrationProbeOptions:
    include_ghz4: bool = True
    wait_for_qpu_result: bool = True

    @classmethod
    def from_payload_json(cls, payload_json: str) -> "CalibrationProbeOptions":
        if not payload_json.strip():
            return cls()
        try:
            parsed = json.loads(payload_json)
        except json.JSONDecodeError as exc:
            raise QuantumDomainError(
                f"Invalid CalibrationProbe payload JSON: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise QuantumDomainError("CalibrationProbe payload must be a JSON object")
        return cls(
            include_ghz4=bool(parsed.get("include_ghz4", True)),
            wait_for_qpu_result=bool(parsed.get("wait_for_qpu_result", True)),
        )


class RunCalibrationProbeUseCase:
    def __init__(
        self,
        job_repo: JobRepositoryPort,
        budget_repo: BudgetLedgerRepositoryPort,
        health_repo: BackendHealthRepositoryPort,
        artifact_store: ArtifactStorePort,
        local_simulator: LocalSimulatorPort,
        qpu_client: QpuClientPort,
        clock: ClockPort,
        metrics: MetricsSinkPort,
        max_local_sim_qubits: int,
    ) -> None:
        self._job_repo = job_repo
        self._budget_repo = budget_repo
        self._health_repo = health_repo
        self._artifact_store = artifact_store
        self._local_simulator = local_simulator
        self._qpu_client = qpu_client
        self._clock = clock
        self._metrics = metrics
        self._max_local_sim_qubits = max_local_sim_qubits
        self._evaluator = CalibrationProbeEvaluator()

    def execute_for_job(self, job: QuantumJob) -> QuantumJob:
        options = CalibrationProbeOptions.from_payload_json(
            job.anonymized_payload_json
        )
        circuit_specs: List[Tuple[str, str]] = [("bell", _BELL_EP)]
        if options.include_ghz4:
            circuit_specs.append(("ghz4", _GHZ4_EP))
        circuit_specs.extend(_CHSH_ENTRYPOINTS)

        compiled: Dict[str, CompiledCircuitBundle] = {}
        for label, entrypoint in circuit_specs:
            compiled[label] = self._local_simulator.compile_entrypoint(
                entrypoint=entrypoint,
                version=OpenQasmVersion.V2_0,
            )

        max_qubits = max(bundle.num_qubits for bundle in compiled.values())
        if job.execution_target is ExecutionTarget.LOCAL_SIM:
            QuantumJob.validate_local_sim_qubits(
                max_qubits,
                self._max_local_sim_qubits,
            )
            return self._run_local(job, circuit_specs, compiled, options.include_ghz4)

        return self._run_real_qpu(
            job,
            circuit_specs,
            compiled,
            options.include_ghz4,
            options.wait_for_qpu_result,
        )

    def _run_local(
        self,
        job: QuantumJob,
        circuit_specs: List[Tuple[str, str]],
        compiled: Dict[str, CompiledCircuitBundle],
        include_ghz4: bool,
    ) -> QuantumJob:
        counts_by_label: Dict[str, Dict[str, int]] = {}
        total_duration = 0.0

        for label, entrypoint in circuit_specs:
            sim = self._local_simulator.simulate_entrypoint(
                entrypoint=entrypoint,
                shots=job.shots,
            )
            counts_by_label[label] = sim.counts
            total_duration += sim.duration_seconds
            bundle = compiled[label]
            self._artifact_store.put_text(
                f"{job.artifact_prefix}/{label}.ll",
                bundle.qir_ll,
                "text/plain",
            )
            self._artifact_store.put_text(
                f"{job.artifact_prefix}/{label}.qasm",
                bundle.qasm,
                "text/plain",
            )

        self._metrics.record_local_sim_duration(
            WorkloadType.CALIBRATION_PROBE,
            total_duration,
        )

        probe_metrics = self._evaluator.evaluate(
            bell_counts=counts_by_label["bell"],
            basis_counts=ChshBasisCounts(
                ab=counts_by_label["chsh_ab"],
                ab_prime=counts_by_label["chsh_ab_prime"],
                a_prime_b=counts_by_label["chsh_a_prime_b"],
                a_prime_b_prime=counts_by_label["chsh_a_prime_b_prime"],
            ),
            shots_per_circuit=job.shots,
            ghz4_counts=counts_by_label["ghz4"] if include_ghz4 else None,
        )

        payload: Dict[str, object] = {
            **probe_metrics.to_dict(),
            "execution_mode": "LOCAL_SIM",
            "total_duration_seconds": total_duration,
            "counts": counts_by_label,
        }
        metrics_json = json.dumps(payload)
        self._artifact_store.put_text(
            f"{job.artifact_prefix}/result.json",
            metrics_json,
            "application/json",
        )

        now = self._clock.now()
        completed = job.transition(
            next_status=JobStatus.COMPLETED,
            updated_at=now,
            outcome=JobOutcome.COMPLETED,
            metrics_json=metrics_json,
        )
        self._job_repo.save(completed)

        health_record = BackendHealthRecord(
            backend_class_id=completed.backend_class_id,
            status=probe_metrics.health_status,
            latest_chsh_s=probe_metrics.chsh_abs_s,
            latest_bell_fidelity=probe_metrics.bell_fidelity,
            last_probed_at=now,
            last_job_id=completed.job_id,
        )
        self._health_repo.upsert(health_record)
        self._metrics.record_backend_health(health_record)
        self._metrics.record_job_outcome(
            completed.workload_type,
            completed.execution_target,
            completed.backend_class_id,
            completed.outcome,
        )
        return completed

    def _run_real_qpu(
        self,
        job: QuantumJob,
        circuit_specs: List[Tuple[str, str]],
        compiled: Dict[str, CompiledCircuitBundle],
        include_ghz4: bool,
        wait_for_qpu_result: bool,
    ) -> QuantumJob:
        now = self._clock.now()
        window = self._budget_repo.get_or_create_active_window(now)
        try:
            reserved_window = self._budget_repo.reserve_millicredits(
                window_id=window.window_id,
                millicredits=job.max_millicredits_limit,
                now=now,
            )
            self._metrics.record_budget_window(reserved_window)
        except BudgetLimitExceededError as exc:
            exceeded = job.transition(
                next_status=JobStatus.BUDGET_EXCEEDED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.BUDGET_EXCEEDED,
                error_code="BUDGET_EXCEEDED",
                error_message=str(exc),
            )
            self._job_repo.save(exceeded)
            self._metrics.record_job_outcome(
                exceeded.workload_type,
                exceeded.execution_target,
                exceeded.backend_class_id,
                exceeded.outcome,
            )
            return exceeded

        quotes: Dict[str, QpuQuote] = {}
        try:
            for label, _ in circuit_specs:
                quotes[label] = self._qpu_client.prepare_and_quote(
                    job_name=f"kinetix-{job.job_id}-{label}",
                    backend_class_id=job.backend_class_id,
                    qasm=compiled[label].qasm,
                    shots=job.shots,
                )
        except QpuUnavailableError as exc:
            return self._fail_qpu_unavailable(
                job,
                window.window_id,
                str(exc),
                refund_spent=0,
            )

        total_quoted = sum(item.quoted_millicredits for item in quotes.values())
        if total_quoted > job.max_millicredits_limit:
            released = self._budget_repo.release_millicredits(
                window_id=window.window_id,
                reserved_millicredits=job.max_millicredits_limit,
                now=self._clock.now(),
            )
            self._metrics.record_budget_window(released)
            exceeded = job.transition(
                next_status=JobStatus.BUDGET_EXCEEDED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.BUDGET_EXCEEDED,
                quoted_millicredits=total_quoted,
                error_code="BUDGET_EXCEEDED",
                error_message=(
                    f"Total probe quote {total_quoted} millicredits exceeds limit "
                    f"{job.max_millicredits_limit}"
                ),
            )
            self._job_repo.save(exceeded)
            self._metrics.record_job_outcome(
                exceeded.workload_type,
                exceeded.execution_target,
                exceeded.backend_class_id,
                exceeded.outcome,
            )
            return exceeded

        expected_labels = [label for label, _ in circuit_specs]
        circuit_quotes = {
            label: quotes[label].quoted_millicredits for label in expected_labels
        }

        try:
            for label, bundle in compiled.items():
                self._artifact_store.put_text(
                    f"{job.artifact_prefix}/{label}.ll",
                    bundle.qir_ll,
                    "text/plain",
                )
                self._artifact_store.put_text(
                    f"{job.artifact_prefix}/{label}.qasm",
                    bundle.qasm,
                    "text/plain",
                )
            quoted_job = job.transition(
                next_status=JobStatus.QUOTED,
                updated_at=self._clock.now(),
                quoted_millicredits=total_quoted,
            )
            self._job_repo.save(quoted_job)
            committed = self._budget_repo.commit_millicredits(
                window_id=window.window_id,
                reserved_millicredits=job.max_millicredits_limit,
                actual_spent_millicredits=total_quoted,
                now=self._clock.now(),
            )
            self._metrics.record_budget_window(committed)
        except Exception as exc:
            released = self._budget_repo.release_millicredits(
                window_id=window.window_id,
                reserved_millicredits=job.max_millicredits_limit,
                now=self._clock.now(),
            )
            self._metrics.record_budget_window(released)
            failed = job.transition(
                next_status=JobStatus.FAILED,
                updated_at=self._clock.now(),
                outcome=JobOutcome.FAILED,
                error_code="PRE_SUBMISSION_ERROR",
                error_message=str(exc),
            )
            self._job_repo.save(failed)
            self._metrics.record_job_outcome(
                failed.workload_type,
                failed.execution_target,
                failed.backend_class_id,
                failed.outcome,
            )
            return failed

        submitted_ids: Dict[str, str] = {}
        try:
            for label, _ in circuit_specs:
                receipt = self._qpu_client.submit_prepared(quotes[label])
                submitted_ids[label] = receipt.openquantum_job_id
        except SubmitUnknownError as exc:
            unknown = quoted_job.transition(
                next_status=JobStatus.SUBMIT_UNKNOWN,
                updated_at=self._clock.now(),
                outcome=JobOutcome.SUBMIT_UNKNOWN,
                spent_millicredits=total_quoted,
                openquantum_job_id=submitted_ids.get("bell"),
                metrics_json=json.dumps(
                    {
                        "openquantum_job_ids": submitted_ids,
                        "expected_circuit_labels": expected_labels,
                        "circuit_quotes": circuit_quotes,
                        "include_ghz4": include_ghz4,
                    }
                ),
                error_code="SUBMIT_UNKNOWN",
                error_message=str(exc),
            )
            self._job_repo.save(unknown)
            self._metrics.record_job_outcome(
                unknown.workload_type,
                unknown.execution_target,
                unknown.backend_class_id,
                unknown.outcome,
            )
            return unknown
        except QpuUnavailableError as exc:
            if not submitted_ids:
                return self._fail_qpu_unavailable(
                    quoted_job,
                    window.window_id,
                    str(exc),
                    refund_spent=total_quoted,
                )
            unknown = quoted_job.transition(
                next_status=JobStatus.SUBMIT_UNKNOWN,
                updated_at=self._clock.now(),
                outcome=JobOutcome.SUBMIT_UNKNOWN,
                spent_millicredits=total_quoted,
                openquantum_job_id=submitted_ids.get("bell"),
                metrics_json=json.dumps(
                    {
                        "openquantum_job_ids": submitted_ids,
                        "expected_circuit_labels": expected_labels,
                        "circuit_quotes": circuit_quotes,
                        "include_ghz4": include_ghz4,
                    }
                ),
                error_code="PARTIAL_SUBMIT_UNKNOWN",
                error_message=str(exc),
            )
            self._job_repo.save(unknown)
            self._metrics.record_job_outcome(
                unknown.workload_type,
                unknown.execution_target,
                unknown.backend_class_id,
                unknown.outcome,
            )
            return unknown

        submitted = quoted_job.transition(
            next_status=JobStatus.SUBMITTED,
            updated_at=self._clock.now(),
            spent_millicredits=total_quoted,
            openquantum_job_id=submitted_ids["bell"],
            metrics_json=json.dumps(
                {
                    "openquantum_job_ids": submitted_ids,
                    "expected_circuit_labels": expected_labels,
                    "circuit_quotes": circuit_quotes,
                    "include_ghz4": include_ghz4,
                }
            ),
        )
        self._job_repo.save(submitted)

        if not wait_for_qpu_result:
            return submitted

        counts_by_label: Dict[str, Dict[str, int]] = {}
        try:
            for label, oq_job_id in submitted_ids.items():
                lookup = self._qpu_client.wait_for_completion(oq_job_id)
                if lookup.status.lower() in _TERMINAL_FAILURE_STATUSES:
                    failed = submitted.transition(
                        next_status=JobStatus.FAILED,
                        updated_at=self._clock.now(),
                        outcome=JobOutcome.FAILED,
                        error_code="QPU_JOB_FAILED",
                        error_message=(
                            f"Remote QPU probe circuit {label} ({oq_job_id}) "
                            f"ended with status {lookup.status}"
                        ),
                    )
                    self._job_repo.save(failed)
                    self._metrics.record_job_outcome(
                        failed.workload_type,
                        failed.execution_target,
                        failed.backend_class_id,
                        failed.outcome,
                    )
                    return failed
                if lookup.counts is None or sum(lookup.counts.values()) <= 0:
                    failed = submitted.transition(
                        next_status=JobStatus.FAILED,
                        updated_at=self._clock.now(),
                        outcome=JobOutcome.QPU_UNAVAILABLE,
                        error_code="QPU_RESULT_UNAVAILABLE",
                        error_message=(
                            f"Completed QPU job {oq_job_id} returned empty shot counts"
                        ),
                    )
                    self._job_repo.save(failed)
                    self._metrics.record_job_outcome(
                        failed.workload_type,
                        failed.execution_target,
                        failed.backend_class_id,
                        failed.outcome,
                    )
                    return failed
                counts_by_label[label] = lookup.counts
                if lookup.calibration_json is not None:
                    self._artifact_store.put_text(
                        f"{job.artifact_prefix}/{label}_calibration.json",
                        lookup.calibration_json,
                        "application/json",
                    )
        except QpuUnavailableError as exc:
            still_running = submitted.transition(
                next_status=JobStatus.RUNNING_ON_QPU,
                updated_at=self._clock.now(),
                outcome=JobOutcome.UNSPECIFIED,
                error_code="QPU_POLL_DEFERRED",
                error_message=str(exc),
            )
            self._job_repo.save(still_running)
            return still_running

        probe_metrics = self._evaluator.evaluate(
            bell_counts=counts_by_label["bell"],
            basis_counts=ChshBasisCounts(
                ab=counts_by_label["chsh_ab"],
                ab_prime=counts_by_label["chsh_ab_prime"],
                a_prime_b=counts_by_label["chsh_a_prime_b"],
                a_prime_b_prime=counts_by_label["chsh_a_prime_b_prime"],
            ),
            shots_per_circuit=job.shots,
            ghz4_counts=counts_by_label["ghz4"] if include_ghz4 else None,
        )

        payload: Dict[str, object] = {
            **probe_metrics.to_dict(),
            "execution_mode": "REAL_QPU",
            "openquantum_job_ids": submitted_ids,
            "counts": counts_by_label,
        }
        metrics_json = json.dumps(payload)
        self._artifact_store.put_text(
            f"{job.artifact_prefix}/result.json",
            metrics_json,
            "application/json",
        )

        completed_now = self._clock.now()
        completed = submitted.transition(
            next_status=JobStatus.COMPLETED,
            updated_at=completed_now,
            outcome=JobOutcome.COMPLETED,
            metrics_json=metrics_json,
        )
        self._job_repo.save(completed)

        health_record = BackendHealthRecord(
            backend_class_id=completed.backend_class_id,
            status=probe_metrics.health_status,
            latest_chsh_s=probe_metrics.chsh_abs_s,
            latest_bell_fidelity=probe_metrics.bell_fidelity,
            last_probed_at=completed_now,
            last_job_id=completed.job_id,
        )
        self._health_repo.upsert(health_record)
        self._metrics.record_backend_health(health_record)
        self._metrics.record_job_outcome(
            completed.workload_type,
            completed.execution_target,
            completed.backend_class_id,
            completed.outcome,
        )
        return completed

    def _fail_qpu_unavailable(
        self,
        job: QuantumJob,
        window_id: str,
        message: str,
        refund_spent: int,
    ) -> QuantumJob:
        if refund_spent > 0:
            updated_window = self._budget_repo.refund_millicredits(
                window_id=window_id,
                spent_millicredits=refund_spent,
                now=self._clock.now(),
            )
        else:
            updated_window = self._budget_repo.release_millicredits(
                window_id=window_id,
                reserved_millicredits=job.max_millicredits_limit,
                now=self._clock.now(),
            )
        self._metrics.record_budget_window(updated_window)
        now = self._clock.now()
        unavailable = job.transition(
            next_status=JobStatus.FAILED,
            updated_at=now,
            outcome=JobOutcome.QPU_UNAVAILABLE,
            spent_millicredits=0,
            error_code="QPU_UNAVAILABLE",
            error_message=message,
        )
        self._job_repo.save(unavailable)
        health_record = BackendHealthRecord(
            backend_class_id=unavailable.backend_class_id,
            status=BackendHealthStatus.UNAVAILABLE,
            latest_chsh_s=None,
            latest_bell_fidelity=None,
            last_probed_at=now,
            last_job_id=unavailable.job_id,
        )
        self._health_repo.upsert(health_record)
        self._metrics.record_backend_health(health_record)
        self._metrics.record_job_outcome(
            unavailable.workload_type,
            unavailable.execution_target,
            unavailable.backend_class_id,
            unavailable.outcome,
        )
        return unavailable
