from dataclasses import dataclass
from datetime import datetime
from typing import Tuple


@dataclass(frozen=True)
class FrozenQaoaAngles:
    angle_id: str
    workload_key: str
    depth_p: int
    gammas: Tuple[float, ...]
    betas: Tuple[float, ...]
    approximation_ratio: float
    calibrated_backend_id: str
    created_at: datetime
