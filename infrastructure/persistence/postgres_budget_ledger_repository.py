from datetime import datetime, timedelta
from typing import Tuple

from application.ports.budget_ledger_repository import BudgetLedgerRepositoryPort
from domain.budget_ledger import BudgetLedgerWindow
from domain.errors import BudgetLimitExceededError
from infrastructure.persistence.database import PostgresDatabase


class PostgresBudgetLedgerRepository(BudgetLedgerRepositoryPort):
    def __init__(
        self,
        db: PostgresDatabase,
        allocated_millicredits: int,
        max_millicredits_per_job: int,
    ) -> None:
        self._db = db
        self._allocated_millicredits = allocated_millicredits
        self._max_millicredits_per_job = max_millicredits_per_job

    def get_or_create_active_window(self, now: datetime) -> BudgetLedgerWindow:
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT window_id, window_start, window_end, "
                    "millicredits_allocated, millicredits_reserved, "
                    "millicredits_spent, max_millicredits_per_job "
                    "FROM quantum_budget_ledger "
                    "WHERE window_start <= %s AND window_end > %s "
                    "ORDER BY window_start DESC LIMIT 1",
                    (now, now),
                )
                row = cur.fetchone()
                if row is not None:
                    return self._row_to_window(row)

                window_start = now
                window_end = now + timedelta(days=90)
                window_id = f"spark-90d-{window_start.strftime('%Y%m%d')}"
                cur.execute(
                    "INSERT INTO quantum_budget_ledger ("
                    "window_id, window_start, window_end, millicredits_allocated, "
                    "millicredits_reserved, millicredits_spent, max_millicredits_per_job"
                    ") VALUES (%s, %s, %s, %s, 0, 0, %s) "
                    "ON CONFLICT (window_id) DO NOTHING",
                    (
                        window_id,
                        window_start,
                        window_end,
                        self._allocated_millicredits,
                        self._max_millicredits_per_job,
                    ),
                )
                cur.execute(
                    "SELECT window_id, window_start, window_end, "
                    "millicredits_allocated, millicredits_reserved, "
                    "millicredits_spent, max_millicredits_per_job "
                    "FROM quantum_budget_ledger WHERE window_id = %s",
                    (window_id,),
                )
                created_row = cur.fetchone()
            conn.commit()
        if created_row is None:
            raise BudgetLimitExceededError("Failed to initialize budget ledger window")
        return self._row_to_window(created_row)

    def reserve_millicredits(
        self,
        window_id: str,
        millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                window = self._lock_window(cur, window_id)
                updated = window.reserve(millicredits)
                cur.execute(
                    "UPDATE quantum_budget_ledger SET "
                    "millicredits_reserved = %s, updated_at = %s "
                    "WHERE window_id = %s",
                    (updated.millicredits_reserved, now, window_id),
                )
            conn.commit()
        return updated

    def commit_millicredits(
        self,
        window_id: str,
        reserved_millicredits: int,
        actual_spent_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                window = self._lock_window(cur, window_id)
                updated = window.commit(
                    reserved_millicredits=reserved_millicredits,
                    actual_spent_millicredits=actual_spent_millicredits,
                )
                cur.execute(
                    "UPDATE quantum_budget_ledger SET "
                    "millicredits_reserved = %s, millicredits_spent = %s, updated_at = %s "
                    "WHERE window_id = %s",
                    (
                        updated.millicredits_reserved,
                        updated.millicredits_spent,
                        now,
                        window_id,
                    ),
                )
            conn.commit()
        return updated

    def release_millicredits(
        self,
        window_id: str,
        reserved_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                window = self._lock_window(cur, window_id)
                updated = window.release(reserved_millicredits)
                cur.execute(
                    "UPDATE quantum_budget_ledger SET "
                    "millicredits_reserved = %s, updated_at = %s "
                    "WHERE window_id = %s",
                    (updated.millicredits_reserved, now, window_id),
                )
            conn.commit()
        return updated

    def refund_millicredits(
        self,
        window_id: str,
        spent_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        with self._db.connect() as conn:
            with conn.cursor() as cur:
                window = self._lock_window(cur, window_id)
                updated = window.refund(spent_millicredits)
                cur.execute(
                    "UPDATE quantum_budget_ledger SET "
                    "millicredits_spent = %s, updated_at = %s "
                    "WHERE window_id = %s",
                    (updated.millicredits_spent, now, window_id),
                )
            conn.commit()
        return updated

    def _lock_window(self, cur: object, window_id: str) -> BudgetLedgerWindow:
        execute_fn = getattr(cur, "execute")
        fetchone_fn = getattr(cur, "fetchone")
        execute_fn(
            "SELECT window_id, window_start, window_end, "
            "millicredits_allocated, millicredits_reserved, "
            "millicredits_spent, max_millicredits_per_job "
            "FROM quantum_budget_ledger WHERE window_id = %s FOR UPDATE",
            (window_id,),
        )
        row = fetchone_fn()
        if row is None:
            raise BudgetLimitExceededError(f"Budget window not found: {window_id}")
        return self._row_to_window(row)

    def _row_to_window(self, row: Tuple[object, ...]) -> BudgetLedgerWindow:
        start = row[1]
        end = row[2]
        if not isinstance(start, datetime) or not isinstance(end, datetime):
            raise ValueError("Invalid timestamp in quantum_budget_ledger")
        return BudgetLedgerWindow(
            window_id=str(row[0]),
            window_start=start,
            window_end=end,
            millicredits_allocated=int(str(row[3])),
            millicredits_reserved=int(str(row[4])),
            millicredits_spent=int(str(row[5])),
            max_millicredits_per_job=int(str(row[6])),
        )
