import logging
import os
from pathlib import Path

from domain.errors import InvalidConfigurationError
from infrastructure.persistence.database import PostgresDatabase

_LOGGER = logging.getLogger(__name__)


def run_migrations() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if not database_url:
        raise InvalidConfigurationError(
            "Required environment variable is missing or empty: DATABASE_URL"
        )
    db = PostgresDatabase(database_url)
    applied = db.apply_migrations(Path("migrations"))
    _LOGGER.info("Applied %d quantum database migrations", applied)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_migrations())
