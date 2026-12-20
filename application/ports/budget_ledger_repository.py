from abc import ABC, abstractmethod
from datetime import datetime

from domain.budget_ledger import BudgetLedgerWindow


class BudgetLedgerRepositoryPort(ABC):
    @abstractmethod
    def get_or_create_active_window(self, now: datetime) -> BudgetLedgerWindow:
        raise NotImplementedError

    @abstractmethod
    def reserve_millicredits(
        self,
        window_id: str,
        millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        raise NotImplementedError

    @abstractmethod
    def commit_millicredits(
        self,
        window_id: str,
        reserved_millicredits: int,
        actual_spent_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        raise NotImplementedError

    @abstractmethod
    def release_millicredits(
        self,
        window_id: str,
        reserved_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        raise NotImplementedError

    @abstractmethod
    def refund_millicredits(
        self,
        window_id: str,
        spent_millicredits: int,
        now: datetime,
    ) -> BudgetLedgerWindow:
        raise NotImplementedError
