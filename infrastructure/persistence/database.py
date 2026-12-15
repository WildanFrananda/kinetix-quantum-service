from pathlib import Path

import psycopg


class PostgresDatabase:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def connect(self) -> psycopg.Connection[tuple[object, ...]]:
        return psycopg.connect(self._dsn)

    def ping(self) -> bool:
        try:
            with self.connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    row = cur.fetchone()
                    return row is not None and row[0] == 1
        except psycopg.Error:
            return False

    def apply_migrations(self, migrations_dir: Path) -> int:
        applied = 0
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "CREATE TABLE IF NOT EXISTS schema_migrations ("
                    "version TEXT PRIMARY KEY, "
                    "applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()"
                    ")"
                )
            conn.commit()

            for sql_file in sorted(migrations_dir.glob("*.sql")):
                version = sql_file.name
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT 1 FROM schema_migrations WHERE version = %s",
                        (version,),
                    )
                    if cur.fetchone() is not None:
                        continue
                    sql = sql_file.read_text(encoding="utf-8")
                    cur.execute(sql)
                    cur.execute(
                        "INSERT INTO schema_migrations (version) VALUES (%s)",
                        (version,),
                    )
                conn.commit()
                applied += 1
        return applied
