from datetime import datetime
from typing import List, Tuple

from application.ports.backend_health_repository import BackendHealthRepositoryPort
from domain.backend_health import BackendHealthRecord
from domain.enums import BackendHealthStatus
from infrastructure.persistence.database import PostgresDatabase


class PostgresBackendHealthRepository(BackendHealthRepositoryPort):
    def __init__(self, db: PostgresDatabase) -> None:
        self._db = db

    def upsert(self, record: BackendHealthRecord) -> None:
        sql = (
            "INSERT INTO quantum_backend_health ("
            "backend_class_id, status, latest_chsh_s, latest_bell_fidelity, "
            "last_probed_at, last_job_id"
            ") VALUES (%s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (backend_class_id) DO UPDATE SET "
            "status = EXCLUDED.status, "
            "latest_chsh_s = EXCLUDED.latest_chsh_s, "
            "latest_bell_fidelity = EXCLUDED.latest_bell_fidelity, "
            "last_probed_at = EXCLUDED.last_probed_at, "
            "last_job_id = EXCLUDED.last_job_id"
        )
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        record.backend_class_id,
                        record.status.value,
                        record.latest_chsh_s,
                        record.latest_bell_fidelity,
                        record.last_probed_at,
                        record.last_job_id,
                    ),
                )
            conn.commit()

    def list_all(self) -> List[BackendHealthRecord]:
        sql = (
            "SELECT backend_class_id, status, latest_chsh_s, latest_bell_fidelity, "
            "last_probed_at, last_job_id "
            "FROM quantum_backend_health ORDER BY backend_class_id ASC"
        )
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                rows = cur.fetchall()
        return [self._row_to_record(row) for row in rows]

    def _row_to_record(self, row: Tuple[object, ...]) -> BackendHealthRecord:
        probed_at = row[4]
        if not isinstance(probed_at, datetime):
            raise ValueError("Invalid timestamp in quantum_backend_health")
        chsh_raw = row[2]
        fidelity_raw = row[3]
        return BackendHealthRecord(
            backend_class_id=str(row[0]),
            status=BackendHealthStatus(str(row[1])),
            latest_chsh_s=None if chsh_raw is None else float(str(chsh_raw)),
            latest_bell_fidelity=(
                None if fidelity_raw is None else float(str(fidelity_raw))
            ),
            last_probed_at=probed_at,
            last_job_id=str(row[5]),
        )
