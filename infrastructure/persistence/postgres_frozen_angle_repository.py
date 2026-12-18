import json
from datetime import datetime
from typing import Optional, Tuple

from application.ports.frozen_angle_repository import FrozenAngleRepositoryPort
from domain.frozen_angles import FrozenQaoaAngles
from infrastructure.persistence.database import PostgresDatabase


class PostgresFrozenAngleRepository(FrozenAngleRepositoryPort):
    def __init__(self, db: PostgresDatabase) -> None:
        self._db = db

    def save(self, angles: FrozenQaoaAngles) -> None:
        sql = (
            "INSERT INTO quantum_frozen_angles ("
            "angle_id, workload_key, depth_p, gammas_json, betas_json, "
            "approximation_ratio, calibrated_backend_id, created_at"
            ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
        )
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        angles.angle_id,
                        angles.workload_key,
                        angles.depth_p,
                        json.dumps(list(angles.gammas)),
                        json.dumps(list(angles.betas)),
                        angles.approximation_ratio,
                        angles.calibrated_backend_id,
                        angles.created_at,
                    ),
                )
            conn.commit()

    def get_latest(
        self,
        workload_key: str,
        depth_p: int,
    ) -> Optional[FrozenQaoaAngles]:
        sql = (
            "SELECT angle_id, workload_key, depth_p, gammas_json, betas_json, "
            "approximation_ratio, calibrated_backend_id, created_at "
            "FROM quantum_frozen_angles "
            "WHERE workload_key = %s AND depth_p = %s "
            "ORDER BY created_at DESC LIMIT 1"
        )
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (workload_key, depth_p))
                row = cur.fetchone()
        return None if row is None else self._row_to_angles(row)

    def _row_to_angles(self, row: Tuple[object, ...]) -> FrozenQaoaAngles:
        created = row[7]
        if not isinstance(created, datetime):
            raise ValueError("Invalid timestamp in quantum_frozen_angles")
        gammas = tuple(float(x) for x in json.loads(str(row[3])))
        betas = tuple(float(x) for x in json.loads(str(row[4])))
        return FrozenQaoaAngles(
            angle_id=str(row[0]),
            workload_key=str(row[1]),
            depth_p=int(str(row[2])),
            gammas=gammas,
            betas=betas,
            approximation_ratio=float(str(row[5])),
            calibrated_backend_id=str(row[6]),
            created_at=created,
        )
