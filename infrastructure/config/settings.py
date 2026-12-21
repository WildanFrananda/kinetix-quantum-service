import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from domain.errors import InvalidConfigurationError
from domain.spiffe_policy import SpiffeAllowList


@dataclass(frozen=True)
class QuantumServiceConfig:
    service_version: str
    grpc_host: str
    grpc_port: int
    http_host: str
    http_port: int
    log_level: str
    shutdown_grace_seconds: int
    pki_dir: Path
    spiffe_allow_list: SpiffeAllowList
    database_url: str
    object_store_endpoint: str
    object_store_bucket: str
    object_store_region: str
    object_store_access_key: str
    object_store_secret_key: str
    openquantum_client_id: str
    openquantum_client_secret: str
    openquantum_job_subcategory_id: str
    window_allocated_millicredits: int
    max_millicredits_per_job: int
    max_local_sim_qubits: int
    warehouse_grpc_url: str
    matching_grpc_url: str

    @classmethod
    def from_env(
        cls,
        env: Optional[Mapping[str, str]] = None,
    ) -> "QuantumServiceConfig":
        source = os.environ if env is None else env
        service_version = cls._resolve_version(source)
        grpc_host = cls._require(source, "KINETIX_QUANTUM_GRPC_HOST")
        grpc_port = cls._require_positive_int(source, "KINETIX_QUANTUM_GRPC_PORT")
        http_host = cls._require(source, "KINETIX_QUANTUM_HTTP_HOST")
        http_port = cls._require_positive_int(source, "KINETIX_QUANTUM_HTTP_PORT")
        log_level = cls._require(source, "KINETIX_QUANTUM_LOG_LEVEL")
        shutdown_grace = cls._require_positive_int(
            source,
            "KINETIX_QUANTUM_SHUTDOWN_GRACE_SECONDS",
        )
        pki_dir = Path(cls._require(source, "KINETIX_PKI_DIR"))
        allow_list = SpiffeAllowList.parse(
            raw_trust_domains=cls._require(source, "KINETIX_TRUST_DOMAIN"),
            raw_allowed_callers=cls._require(source, "KINETIX_GRPC_ALLOWED_CALLERS"),
        )
        database_url = cls._require(source, "DATABASE_URL")
        object_store_endpoint = cls._require(source, "OBJECT_STORE_ENDPOINT")
        object_store_bucket = cls._require(source, "OBJECT_STORE_BUCKET")
        object_store_region = cls._require(source, "OBJECT_STORE_REGION")
        object_store_access_key = cls._require(source, "OBJECT_STORE_ACCESS_KEY")
        object_store_secret_key = cls._require(source, "OBJECT_STORE_SECRET_KEY")
        openquantum_client_id = cls._require(source, "OPENQUANTUM_CLIENT_ID")
        openquantum_client_secret = cls._require(source, "OPENQUANTUM_CLIENT_SECRET")
        openquantum_subcategory = cls._require(source, "OPENQUANTUM_JOB_SUBCATEGORY_ID")
        window_allocated = cls._require_positive_int(
            source,
            "QUANTUM_WINDOW_ALLOCATED_MILLICREDITS",
        )
        max_per_job = cls._require_positive_int(
            source,
            "QUANTUM_MAX_MILLICREDITS_PER_JOB",
        )
        max_local_sim_qubits = cls._require_positive_int(
            source,
            "QUANTUM_MAX_LOCAL_SIM_QUBITS",
        )
        warehouse_grpc_url = cls._require(source, "WAREHOUSE_GRPC_URL")
        matching_grpc_url = cls._require(source, "MATCHING_GRPC_URL")
        if max_per_job > window_allocated:
            raise InvalidConfigurationError(
                "QUANTUM_MAX_MILLICREDITS_PER_JOB cannot exceed QUANTUM_WINDOW_ALLOCATED_MILLICREDITS"
            )
        if max_local_sim_qubits > 16:
            raise InvalidConfigurationError(
                "QUANTUM_MAX_LOCAL_SIM_QUBITS cannot exceed safety ceiling 16"
            )

        return cls(
            service_version=service_version,
            grpc_host=grpc_host,
            grpc_port=grpc_port,
            http_host=http_host,
            http_port=http_port,
            log_level=log_level,
            shutdown_grace_seconds=shutdown_grace,
            pki_dir=pki_dir,
            spiffe_allow_list=allow_list,
            database_url=database_url,
            object_store_endpoint=object_store_endpoint,
            object_store_bucket=object_store_bucket,
            object_store_region=object_store_region,
            object_store_access_key=object_store_access_key,
            object_store_secret_key=object_store_secret_key,
            openquantum_client_id=openquantum_client_id,
            openquantum_client_secret=openquantum_client_secret,
            openquantum_job_subcategory_id=openquantum_subcategory,
            window_allocated_millicredits=window_allocated,
            max_millicredits_per_job=max_per_job,
            max_local_sim_qubits=max_local_sim_qubits,
            warehouse_grpc_url=warehouse_grpc_url,
            matching_grpc_url=matching_grpc_url,
        )

    @staticmethod
    def _resolve_version(source: Mapping[str, str]) -> str:
        env_version = source.get("KINETIX_SERVICE_VERSION", "").strip()
        if env_version:
            return env_version
        quantum_version = source.get("KINETIX_QUANTUM_SERVICE_VERSION", "").strip()
        if quantum_version:
            return quantum_version
        version_file = Path("VERSION")
        if version_file.is_file():
            file_version = version_file.read_text(encoding="utf-8").strip()
            if file_version:
                return file_version
        raise InvalidConfigurationError("Service version is not configured")

    @staticmethod
    def _require(source: Mapping[str, str], key: str) -> str:
        value = source.get(key, "").strip()
        if not value:
            raise InvalidConfigurationError(
                f"Required environment variable is missing or empty: {key}"
            )
        return value

    @classmethod
    def _require_positive_int(cls, source: Mapping[str, str], key: str) -> int:
        raw = cls._require(source, key)
        try:
            value = int(raw)
        except ValueError as exc:
            raise InvalidConfigurationError(
                f"Environment variable {key} must be an integer, got: {raw}"
            ) from exc
        if value <= 0:
            raise InvalidConfigurationError(
                f"Environment variable {key} must be positive, got: {value}"
            )
        return value
