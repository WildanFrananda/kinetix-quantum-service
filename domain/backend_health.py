from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from domain.enums import BackendHealthStatus


@dataclass(frozen=True)
class BackendHealthRecord:
    backend_class_id: str
    status: BackendHealthStatus
    latest_chsh_s: Optional[float]
    latest_bell_fidelity: Optional[float]
    last_probed_at: datetime
    last_job_id: str
