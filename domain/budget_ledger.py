from dataclasses import dataclass, replace
from datetime import datetime

from domain.errors import BudgetLimitExceededError


@dataclass(frozen=True)
class BudgetLedgerWindow:
    window_id: str
    window_start: datetime
    window_end: datetime
    millicredits_allocated: int
    millicredits_reserved: int
    millicredits_spent: int
    max_millicredits_per_job: int

    @property
    def millicredits_remaining(self) -> int:
        return (
            self.millicredits_allocated
            - self.millicredits_reserved
            - self.millicredits_spent
        )

    def validate_request_limit(self, requested_max_millicredits: int) -> None:
        if requested_max_millicredits <= 0:
            raise BudgetLimitExceededError(
                "REAL_QPU execution requires positive max_millicredits_limit"
            )
        if requested_max_millicredits > self.max_millicredits_per_job:
            raise BudgetLimitExceededError(
                f"Requested limit {requested_max_millicredits} exceeds per-job cap {self.max_millicredits_per_job}"
            )

    def reserve(self, millicredits: int) -> "BudgetLedgerWindow":
        self.validate_request_limit(millicredits)
        if millicredits > self.millicredits_remaining:
            raise BudgetLimitExceededError(
                f"Cannot reserve {millicredits} millicredits with only {self.millicredits_remaining} remaining"
            )
        return replace(
            self,
            millicredits_reserved=self.millicredits_reserved + millicredits,
        )

    def commit(
        self,
        reserved_millicredits: int,
        actual_spent_millicredits: int,
    ) -> "BudgetLedgerWindow":
        if reserved_millicredits < 0 or actual_spent_millicredits < 0:
            raise BudgetLimitExceededError("Credit amounts cannot be negative")
        if reserved_millicredits > self.millicredits_reserved:
            raise BudgetLimitExceededError("Cannot release more than currently reserved")
        if actual_spent_millicredits > reserved_millicredits:
            raise BudgetLimitExceededError(
                f"Actual spend {actual_spent_millicredits} exceeds reservation {reserved_millicredits}"
            )
        return replace(
            self,
            millicredits_reserved=self.millicredits_reserved - reserved_millicredits,
            millicredits_spent=self.millicredits_spent + actual_spent_millicredits,
        )

    def release(self, reserved_millicredits: int) -> "BudgetLedgerWindow":
        if reserved_millicredits < 0:
            raise BudgetLimitExceededError("Release amount cannot be negative")
        if reserved_millicredits > self.millicredits_reserved:
            raise BudgetLimitExceededError("Cannot release more than currently reserved")
        return replace(
            self,
            millicredits_reserved=self.millicredits_reserved - reserved_millicredits,
        )

    def refund(self, spent_millicredits: int) -> "BudgetLedgerWindow":
        if spent_millicredits < 0:
            raise BudgetLimitExceededError("Refund amount cannot be negative")
        if spent_millicredits > self.millicredits_spent:
            raise BudgetLimitExceededError("Cannot refund more than currently spent")
        return replace(
            self,
            millicredits_spent=self.millicredits_spent - spent_millicredits,
        )
