import hashlib
import time
from pathlib import Path
from typing import Dict, Iterable, Sequence

import qdk.qsharp as qsharp

from application.ports.local_simulator import (
    CompiledCircuitBundle,
    LocalSimulationResult,
    LocalSimulatorPort,
)
from domain.enums import OpenQasmVersion
from domain.grover_promo_search import FaultTolerantResourceEstimate
from infrastructure.compiler.qir_transpiler import QirBaseToOpenQasmTranspiler


class QdkLocalSimulatorAdapter(LocalSimulatorPort):
    def __init__(
        self,
        project_root: Path,
        transpiler: QirBaseToOpenQasmTranspiler,
    ) -> None:
        self._project_root = project_root
        self._transpiler = transpiler

    def compile_entrypoint(
        self,
        entrypoint: str,
        version: OpenQasmVersion = OpenQasmVersion.V2_0,
    ) -> CompiledCircuitBundle:
        qsharp.init(
            project_root=str(self._project_root),
            target_profile=qsharp.TargetProfile.Base,
        )
        qir_ll = str(qsharp.compile(entrypoint))
        circuit = self._transpiler.transpile(qir_ll, version=version)
        return CompiledCircuitBundle(
            qs_sha256=self._hash_quantum_sources(),
            qir_ll=qir_ll,
            qasm=circuit.qasm,
            qasm_version=circuit.version,
            num_qubits=circuit.num_qubits,
            num_results=circuit.num_results,
            gate_count=circuit.gate_count,
        )

    def simulate_entrypoint(
        self,
        entrypoint: str,
        shots: int,
    ) -> LocalSimulationResult:
        qsharp.init(
            project_root=str(self._project_root),
            target_profile=qsharp.TargetProfile.Base,
        )
        started = time.perf_counter()
        raw_shots: Sequence[object] = qsharp.run(entrypoint, shots=shots)
        elapsed = time.perf_counter() - started
        bitstrings = tuple(self._normalize_shot(shot) for shot in raw_shots)
        counts: Dict[str, int] = {}
        for bitstring in bitstrings:
            counts[bitstring] = counts.get(bitstring, 0) + 1
        return LocalSimulationResult(
            counts=counts,
            raw_bitstrings=bitstrings,
            duration_seconds=elapsed,
        )

    def estimate_resources(
        self,
        entrypoint: str,
    ) -> FaultTolerantResourceEstimate:
        qsharp.init(project_root=str(self._project_root))
        raw = qsharp.estimate(entrypoint)
        logical = raw["logicalCounts"]
        physical = raw["physicalCounts"]
        return FaultTolerantResourceEstimate(
            logical_qubits=int(logical.get("numQubits", 0)),
            physical_qubits=int(physical.get("physicalQubits", 0)),
            t_count=int(logical.get("tCount", 0)),
            ccz_count=int(logical.get("cczCount", 0)),
            rotation_count=int(logical.get("rotationCount", 0)),
            measurement_count=int(logical.get("measurementCount", 0)),
            runtime_nanoseconds=int(physical.get("runtime", 0)),
            rqops=int(physical.get("rqops", 0)),
        )

    def _hash_quantum_sources(self) -> str:
        digest = hashlib.sha256()
        src_dir = self._project_root / "src"
        for qs_file in sorted(src_dir.rglob("*.qs")):
            rel_name = qs_file.relative_to(src_dir).as_posix()
            digest.update(rel_name.encode("utf-8"))
            digest.update(qs_file.read_bytes())
        return digest.hexdigest()

    def _aggregate_shots(self, raw_shots: Sequence[object]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for shot in raw_shots:
            bitstring = self._normalize_shot(shot)
            counts[bitstring] = counts.get(bitstring, 0) + 1
        return counts

    def _normalize_shot(self, shot: object) -> str:
        if isinstance(shot, (tuple, list)):
            return "".join(self._result_to_bit(item) for item in shot)
        if isinstance(shot, Iterable) and not isinstance(shot, (str, bytes)):
            return "".join(self._result_to_bit(item) for item in shot)
        return self._result_to_bit(shot)

    def _result_to_bit(self, value: object) -> str:
        text = str(value)
        if text == "One" or text == "1":
            return "1"
        if text == "Zero" or text == "0":
            return "0"
        raise ValueError(f"Unexpected QDK measurement result value: {text}")
