from datetime import datetime
from typing import List, Optional, Tuple

from application.ports.job_repository import JobRepositoryPort
from domain.enums import ExecutionTarget, JobOutcome, JobStatus, WorkloadType
from domain.quantum_job import QuantumJob
from infrastructure.persistence.database import PostgresDatabase


class PostgresJobRepository(JobRepositoryPort):
    def __init__(self, db: PostgresDatabase) -> None:
        self._db = db

    def save(self, job: QuantumJob) -> None:
        sql = (
            "INSERT INTO quantum_jobs ("
            "job_id, idempotency_key, workload_type, execution_target, backend_class_id, "
            "shots, num_qubits, status, outcome, max_millicredits_limit, "
            "quoted_millicredits, spent_millicredits, openquantum_job_id, qs_sha256, "
            "artifact_prefix, anonymized_payload_json, metrics_json, error_code, "
            "error_message, requested_by, created_at, updated_at"
            ") VALUES ("
            "%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s"
            ") ON CONFLICT (job_id) DO UPDATE SET "
            "status = EXCLUDED.status, "
            "outcome = EXCLUDED.outcome, "
            "quoted_millicredits = EXCLUDED.quoted_millicredits, "
            "spent_millicredits = EXCLUDED.spent_millicredits, "
            "openquantum_job_id = EXCLUDED.openquantum_job_id, "
            "qs_sha256 = EXCLUDED.qs_sha256, "
            "artifact_prefix = EXCLUDED.artifact_prefix, "
            "metrics_json = EXCLUDED.metrics_json, "
            "error_code = EXCLUDED.error_code, "
            "error_message = EXCLUDED.error_message, "
            "updated_at = EXCLUDED.updated_at"
        )
        params = (
            job.job_id,
            job.idempotency_key,
            job.workload_type.value,
            job.execution_target.value,
            job.backend_class_id,
            job.shots,
            job.num_qubits,
            job.status.value,
            job.outcome.value,
            job.max_millicredits_limit,
            job.quoted_millicredits,
            job.spent_millicredits,
            job.openquantum_job_id,
            job.qs_sha256,
            job.artifact_prefix,
            job.anonymized_payload_json,
            job.metrics_json,
            job.error_code,
            job.error_message,
            job.requested_by,
            job.created_at,
            job.updated_at,
        )
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
            conn.commit()

    def get_by_id(self, job_id: str) -> Optional[QuantumJob]:
        sql = (
            "SELECT job_id, idempotency_key, workload_type, execution_target, "
            "backend_class_id, shots, num_qubits, status, outcome, "
            "max_millicredits_limit, quoted_millicredits, spent_millicredits, "
            "openquantum_job_id, qs_sha256, artifact_prefix, anonymized_payload_json, "
            "metrics_json, error_code, error_message, requested_by, created_at, updated_at "
            "FROM quantum_jobs WHERE job_id = %s"
        )
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (job_id,))
                row = cur.fetchone()
        return None if row is None else self._row_to_job(row)

    def get_by_idempotency_key(self, idempotency_key: str) -> Optional[QuantumJob]:
        sql = (
            "SELECT job_id, idempotency_key, workload_type, execution_target, "
            "backend_class_id, shots, num_qubits, status, outcome, "
            "max_millicredits_limit, quoted_millicredits, spent_millicredits, "
            "openquantum_job_id, qs_sha256, artifact_prefix, anonymized_payload_json, "
            "metrics_json, error_code, error_message, requested_by, created_at, updated_at "
            "FROM quantum_jobs WHERE idempotency_key = %s"
        )
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (idempotency_key,))
                row = cur.fetchone()
        return None if row is None else self._row_to_job(row)

    def list_jobs(
        self,
        limit: int,
        workload_type: Optional[WorkloadType] = None,
        status: Optional[JobStatus] = None,
    ) -> List[QuantumJob]:
        clauses: List[str] = []
        params: List[object] = []
        if workload_type is not None:
            clauses.append("workload_type = %s")
            params.append(workload_type.value)
        if status is not None:
            clauses.append("status = %s")
            params.append(status.value)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        sql = (
            "SELECT job_id, idempotency_key, workload_type, execution_target, "
            "backend_class_id, shots, num_qubits, status, outcome, "
            "max_millicredits_limit, quoted_millicredits, spent_millicredits, "
            "openquantum_job_id, qs_sha256, artifact_prefix, anonymized_payload_json, "
            "metrics_json, error_code, error_message, requested_by, created_at, updated_at "
            f"FROM quantum_jobs{where_sql} ORDER BY created_at DESC LIMIT %s"
        )
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()
        return [self._row_to_job(row) for row in rows]

    def _row_to_job(self, row: Tuple[object, ...]) -> QuantumJob:
        openq_id = row[12]
        created = row[20]
        updated = row[21]
        if not isinstance(created, datetime) or not isinstance(updated, datetime):
            raise ValueError("Invalid timestamp column in quantum_jobs")
        return QuantumJob(
            job_id=str(row[0]),
            idempotency_key=str(row[1]),
            workload_type=WorkloadType(str(row[2])),
            execution_target=ExecutionTarget(str(row[3])),
            backend_class_id=str(row[4]),
            shots=int(str(row[5])),
            num_qubits=int(str(row[6])),
            status=JobStatus(str(row[7])),
            outcome=JobOutcome(str(row[8])),
            max_millicredits_limit=int(str(row[9])),
            quoted_millicredits=int(str(row[10])),
            spent_millicredits=int(str(row[11])),
            openquantum_job_id=None if openq_id is None else str(openq_id),
            qs_sha256=str(row[13]),
            artifact_prefix=str(row[14]),
            anonymized_payload_json=str(row[15]),
            metrics_json=str(row[16]),
            error_code=str(row[17]),
            error_message=str(row[18]),
            requested_by=str(row[19]),
            created_at=created,
            updated_at=updated,
        )
