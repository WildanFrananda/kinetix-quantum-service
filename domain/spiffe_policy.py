from dataclasses import dataclass
from typing import Dict, FrozenSet, Optional, Sequence, Set, Tuple

from domain.errors import InvalidConfigurationError

_SPIFFE_PREFIX = "spiffe://"
_SERVICE_SEGMENT = "/service/"


@dataclass(frozen=True)
class SpiffeAllowList:
    trust_domains: Tuple[str, ...]
    method_rules: Dict[str, FrozenSet[str]]
    service_rules: Dict[str, FrozenSet[str]]

    @classmethod
    def parse(
        cls,
        raw_trust_domains: str,
        raw_allowed_callers: str,
    ) -> "SpiffeAllowList":
        domains = tuple(
            part.strip()
            for part in raw_trust_domains.split(",")
            if part.strip()
        )
        if not domains:
            raise InvalidConfigurationError("KINETIX_TRUST_DOMAIN must not be empty")

        method_map: Dict[str, Set[str]] = {}
        service_map: Dict[str, Set[str]] = {}

        entries = [
            item.strip()
            for item in raw_allowed_callers.split(",")
            if item.strip()
        ]
        if not entries:
            raise InvalidConfigurationError(
                "KINETIX_GRPC_ALLOWED_CALLERS must contain at least one rule"
            )

        for entry in entries:
            if "@" not in entry:
                raise InvalidConfigurationError(
                    f"Invalid allow-list rule (missing @): {entry}"
                )
            caller, target = entry.split("@", 1)
            caller = caller.strip()
            target = target.strip().lstrip("/")
            if not caller or not target:
                raise InvalidConfigurationError(f"Malformed allow-list rule: {entry}")
            if "/" in target:
                full_method = f"/{target}"
                method_map.setdefault(full_method, set()).add(caller)
            else:
                service_prefix = f"/{target}/"
                service_map.setdefault(service_prefix, set()).add(caller)

        return cls(
            trust_domains=domains,
            method_rules={k: frozenset(v) for k, v in method_map.items()},
            service_rules={k: frozenset(v) for k, v in service_map.items()},
        )

    def extract_service(self, sans: Sequence[object]) -> Optional[str]:
        prefixes = tuple(
            f"{_SPIFFE_PREFIX}{domain}{_SERVICE_SEGMENT}"
            for domain in self.trust_domains
        )
        for san in sans:
            text = san.decode("utf-8", errors="ignore") if isinstance(san, bytes) else str(san)
            for prefix in prefixes:
                if not text.startswith(prefix):
                    continue
                service_name = text[len(prefix) :]
                if service_name and "/" not in service_name:
                    return service_name
        return None

    def is_allowed(self, caller_service: Optional[str], grpc_method: str) -> bool:
        if caller_service is None:
            return False
        if caller_service in self.method_rules.get(grpc_method, frozenset()):
            return True
        for prefix, callers in self.service_rules.items():
            if grpc_method.startswith(prefix) and caller_service in callers:
                return True
        return False
