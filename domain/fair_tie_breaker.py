import hashlib
import json
import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence

from domain.errors import QuantumDomainError, QubitLimitExceededError


@dataclass(frozen=True)
class FairTieBreakerMetrics:
    num_candidates: int
    num_bits: int
    selected_candidate_index: int
    accepted_samples: int
    rejected_samples: int
    rejection_rate: float
    candidate_histogram: Dict[str, int]
    empirical_entropy_bits: float
    ideal_entropy_bits: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "num_candidates": self.num_candidates,
            "num_bits": self.num_bits,
            "selected_candidate_index": self.selected_candidate_index,
            "accepted_samples": self.accepted_samples,
            "rejected_samples": self.rejected_samples,
            "rejection_rate": self.rejection_rate,
            "candidate_histogram": self.candidate_histogram,
            "empirical_entropy_bits": self.empirical_entropy_bits,
            "ideal_entropy_bits": self.ideal_entropy_bits,
        }


class FairTieBreakerEvaluator:
    def required_bits(
        self,
        num_candidates: int,
        max_qubits: int = 16,
    ) -> int:
        if num_candidates < 2:
            raise QuantumDomainError("num_candidates must be at least 2")
        bits = math.ceil(math.log2(num_candidates))
        if bits > max_qubits:
            raise QubitLimitExceededError(
                f"Fair tie-breaker requires {bits} qubits, exceeding cap {max_qubits}"
            )
        return bits

    def evaluate_shots(
        self,
        num_candidates: int,
        shot_bitstrings: Sequence[str],
    ) -> FairTieBreakerMetrics:
        num_bits = self.required_bits(num_candidates)
        if not shot_bitstrings:
            raise QuantumDomainError("Fair tie-breaker requires at least one shot")

        histogram: Dict[int, int] = {idx: 0 for idx in range(num_candidates)}
        selected: Optional[int] = None
        accepted = 0
        rejected = 0

        for bitstring in shot_bitstrings:
            if len(bitstring) != num_bits or any(c not in ("0", "1") for c in bitstring):
                raise QuantumDomainError(
                    f"Malformed {num_bits}-bit shot bitstring: {bitstring}"
                )
            value = int(bitstring, 2)
            if value < num_candidates:
                if selected is None:
                    selected = value
                histogram[value] += 1
                accepted += 1
            else:
                rejected += 1

        if selected is None or accepted == 0:
            raise QuantumDomainError(
                "All quantum samples fell in the rejection region; increase shots"
            )

        total = accepted + rejected
        empirical_entropy = self._shannon_entropy(histogram, accepted)
        ideal_entropy = math.log2(num_candidates)

        return FairTieBreakerMetrics(
            num_candidates=num_candidates,
            num_bits=num_bits,
            selected_candidate_index=selected,
            accepted_samples=accepted,
            rejected_samples=rejected,
            rejection_rate=rejected / total,
            candidate_histogram={str(k): v for k, v in histogram.items()},
            empirical_entropy_bits=empirical_entropy,
            ideal_entropy_bits=ideal_entropy,
        )

    def evaluate_from_counts(
        self,
        num_candidates: int,
        counts: Mapping[str, int],
        audit_seed_id: str,
    ) -> FairTieBreakerMetrics:
        num_bits = self.required_bits(num_candidates)
        histogram: Dict[int, int] = {idx: 0 for idx in range(num_candidates)}
        accepted = 0
        rejected = 0

        for bitstring, count in counts.items():
            if count < 0:
                raise QuantumDomainError("Shot counts cannot be negative")
            if len(bitstring) != num_bits or any(c not in ("0", "1") for c in bitstring):
                raise QuantumDomainError(
                    f"Malformed {num_bits}-bit shot bitstring: {bitstring}"
                )
            value = int(bitstring, 2)
            if value < num_candidates:
                histogram[value] += count
                accepted += count
            else:
                rejected += count

        if accepted == 0:
            raise QuantumDomainError(
                "All quantum samples fell in the rejection region; increase shots"
            )

        selected = self._auditable_draw_from_histogram(
            num_candidates=num_candidates,
            histogram=histogram,
            accepted=accepted,
            audit_seed_id=audit_seed_id,
        )
        total = accepted + rejected
        empirical_entropy = self._shannon_entropy(histogram, accepted)
        ideal_entropy = math.log2(num_candidates)

        return FairTieBreakerMetrics(
            num_candidates=num_candidates,
            num_bits=num_bits,
            selected_candidate_index=selected,
            accepted_samples=accepted,
            rejected_samples=rejected,
            rejection_rate=rejected / total,
            candidate_histogram={str(k): v for k, v in histogram.items()},
            empirical_entropy_bits=empirical_entropy,
            ideal_entropy_bits=ideal_entropy,
        )

    def _auditable_draw_from_histogram(
        self,
        num_candidates: int,
        histogram: Mapping[int, int],
        accepted: int,
        audit_seed_id: str,
    ) -> int:
        canonical = json.dumps(
            {
                "audit_seed_id": audit_seed_id,
                "histogram": {str(k): histogram[k] for k in range(num_candidates)},
            },
            sort_keys=True,
        ).encode("utf-8")
        digest = hashlib.sha256(canonical).digest()
        limit = (1 << 64) - ((1 << 64) % accepted)
        counter = 0
        while True:
            block = hashlib.sha256(digest + counter.to_bytes(4, "big")).digest()
            sample = int.from_bytes(block[:8], "big")
            if sample < limit:
                target = sample % accepted
                cumulative = 0
                for idx in range(num_candidates):
                    cumulative += histogram[idx]
                    if target < cumulative:
                        return idx
            counter += 1

    def _shannon_entropy(self, histogram: Mapping[int, int], total: int) -> float:
        entropy = 0.0
        for count in histogram.values():
            if count <= 0:
                continue
            prob = count / total
            entropy -= prob * math.log2(prob)
        return entropy
