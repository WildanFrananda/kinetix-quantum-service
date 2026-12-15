# kinetix-quantum-service

Asynchronous hybrid quantum-classical optimization, circuit execution, and benchmarking service for the Kinetix e-commerce ecosystem.

Architecture and gated plan: `kinetix-infrastructure/docs/QUANTUM-SERVICE.md`.

## Ports
- `:50062` — mTLS SPIFFE gRPC (`quantum.v1.QuantumService` + `grpc.health.v1.Health`)
- `:8016` — HTTP operational surface (`/health`, `/health/ready`, `/metrics`)

## Verification

```sh
./bin/ci
```
