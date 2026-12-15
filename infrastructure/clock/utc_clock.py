from datetime import datetime, timezone

from application.ports.clock import ClockPort


class UtcClock(ClockPort):
    def now(self) -> datetime:
        return datetime.now(timezone.utc)
