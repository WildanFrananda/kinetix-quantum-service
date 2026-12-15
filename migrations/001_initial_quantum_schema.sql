CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS quantum_budget_ledger (
    window_id TEXT PRIMARY KEY,
    window_start TIMESTAMPTZ NOT NULL,
    window_end TIMESTAMPTZ NOT NULL,
    millicredits_allocated BIGINT NOT NULL CHECK (millicredits_allocated >= 0),
    millicredits_reserved BIGINT NOT NULL DEFAULT 0 CHECK (millicredits_reserved >= 0),
    millicredits_spent BIGINT NOT NULL DEFAULT 0 CHECK (millicredits_spent >= 0),
    max_millicredits_per_job BIGINT NOT NULL CHECK (max_millicredits_per_job > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (millicredits_reserved + millicredits_spent <= millicredits_allocated)
);

CREATE TABLE IF NOT EXISTS quantum_jobs (
    job_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    workload_type TEXT NOT NULL,
    execution_target TEXT NOT NULL,
    backend_class_id TEXT NOT NULL,
    shots INTEGER NOT NULL CHECK (shots > 0),
    num_qubits INTEGER NOT NULL CHECK (num_qubits > 0),
    status TEXT NOT NULL,
    outcome TEXT NOT NULL,
    max_millicredits_limit BIGINT NOT NULL DEFAULT 0 CHECK (max_millicredits_limit >= 0),
    quoted_millicredits BIGINT NOT NULL DEFAULT 0 CHECK (quoted_millicredits >= 0),
    spent_millicredits BIGINT NOT NULL DEFAULT 0 CHECK (spent_millicredits >= 0),
    openquantum_job_id TEXT,
    qs_sha256 TEXT NOT NULL DEFAULT '',
    artifact_prefix TEXT NOT NULL DEFAULT '',
    anonymized_payload_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    error_code TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    requested_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_quantum_jobs_status
    ON quantum_jobs (status, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_quantum_jobs_workload_created
    ON quantum_jobs (workload_type, created_at DESC);

CREATE TABLE IF NOT EXISTS quantum_backend_health (
    backend_class_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    latest_chsh_s DOUBLE PRECISION,
    latest_bell_fidelity DOUBLE PRECISION,
    last_probed_at TIMESTAMPTZ NOT NULL,
    last_job_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quantum_frozen_angles (
    angle_id TEXT PRIMARY KEY,
    workload_key TEXT NOT NULL,
    depth_p INTEGER NOT NULL CHECK (depth_p > 0),
    gammas_json TEXT NOT NULL,
    betas_json TEXT NOT NULL,
    approximation_ratio DOUBLE PRECISION NOT NULL,
    calibrated_backend_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_quantum_frozen_angles_workload
    ON quantum_frozen_angles (workload_key, depth_p, created_at DESC);
