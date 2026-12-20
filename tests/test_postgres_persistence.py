import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from domain.backend_health import BackendHealthRecord
from domain.enums import (
    BackendHealthStatus,
    ExecutionTarget,
    JobOutcome,
    JobStatus,
    WorkloadType,
)
from domain.quantum_job import QuantumJob
from infrastructure.persistence.database import PostgresDatabase
from infrastructure.persistence.postgres_backend_health_repository import (
    PostgresBackendHealthRepository,
)
from infrastructure.persistence.postgres_budget_ledger_repository import (
    PostgresBudgetLedgerRepository,
)
from infrastructure.persistence.postgres_job_repository import PostgresJobRepository


@pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"),
    reason="TEST_DATABASE_URL not configured",
)
def test_postgres_migrations_idempotent_and_repositories_round_trip() -> None:
    dsn = os.environ["TEST_DATABASE_URL"]
    db = PostgresDatabase(dsn)
    assert db.ping() is True

    first_applied = db.apply_migrations(Path("migrations"))
    second_applied = db.apply_migrations(Path("migrations"))
    assert first_applied >= 0
    assert second_applied == 0

    now = datetime(2026, 12, 14, 14, 0, 0, tzinfo=timezone.utc)
    budget_repo = PostgresBudgetLedgerRepository(
        db=db,
        allocated_millicredits=25000,
        max_millicredits_per_job=1500,
    )
    window = budget_repo.get_or_create_active_window(now)
    reserved = budget_repo.reserve_millicredits(window.window_id, 1500, now)
    assert reserved.millicredits_reserved == window.millicredits_reserved + 1500

    committed = budget_repo.commit_millicredits(
        window_id=window.window_id,
        reserved_millicredits=1500,
        actual_spent_millicredits=1000,
        now=now,
    )
    assert committed.millicredits_reserved == window.millicredits_reserved
    assert committed.millicredits_spent == window.millicredits_spent + 1000

    refunded = budget_repo.refund_millicredits(
        window_id=window.window_id,
        spent_millicredits=400,
        now=now,
    )
    assert refunded.millicredits_spent == window.millicredits_spent + 600

    job_repo = PostgresJobRepository(db)
    job = QuantumJob(
        job_id="pg-test-job-1",
        idempotency_key="pg-idem-1",
        workload_type=WorkloadType.CALIBRATION_PROBE,
        execution_target=ExecutionTarget.LOCAL_SIM,
        backend_class_id="local:qdk",
        shots=256,
        num_qubits=2,
        status=JobStatus.COMPLETED,
        outcome=JobOutcome.COMPLETED,
        max_millicredits_limit=0,
        quoted_millicredits=0,
        spent_millicredits=0,
        openquantum_job_id=None,
        qs_sha256="b" * 64,
        artifact_prefix="jobs/pg-test-job-1",
        anonymized_payload_json="{}",
        metrics_json='{"counts":{"00":128,"11":128}}',
        error_code="",
        error_message="",
        requested_by="pg-test",
        created_at=now,
        updated_at=now,
    )
    job_repo.save(job)
    loaded = job_repo.get_by_id("pg-test-job-1")
    assert loaded is not None
    assert loaded.idempotency_key == "pg-idem-1"
    assert loaded.status is JobStatus.COMPLETED

    health_repo = PostgresBackendHealthRepository(db)
    health_repo.upsert(
        BackendHealthRecord(
            backend_class_id="iqm:garnet",
            status=BackendHealthStatus.HEALTHY,
            latest_chsh_s=2.61,
            latest_bell_fidelity=0.90625,
            last_probed_at=now,
            last_job_id="pg-test-job-1",
        )
    )
    records = health_repo.list_all()
    assert any(r.backend_class_id == "iqm:garnet" for r in records)
