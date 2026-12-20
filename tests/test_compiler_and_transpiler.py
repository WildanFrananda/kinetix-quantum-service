from pathlib import Path

import pytest

from domain.enums import OpenQasmVersion
from domain.errors import UnsupportedQirInstructionError
from infrastructure.compiler.qdk_adapter import QdkLocalSimulatorAdapter
from infrastructure.compiler.qir_transpiler import QirBaseToOpenQasmTranspiler


def test_qdk_adapter_compiles_and_simulates_bell_circuit() -> None:
    adapter = QdkLocalSimulatorAdapter(
        project_root=Path("quantum"),
        transpiler=QirBaseToOpenQasmTranspiler(),
    )
    bundle = adapter.compile_entrypoint(
        "Kinetix.Quantum.Workloads.BellProbe()",
        version=OpenQasmVersion.V2_0,
    )

    assert len(bundle.qs_sha256) == 64
    assert bundle.num_qubits == 2
    assert bundle.num_results == 2
    assert "h q[0];" in bundle.qasm
    assert "cx q[0], q[1];" in bundle.qasm

    sim = adapter.simulate_entrypoint("Kinetix.Quantum.Workloads.BellProbe()", shots=256)
    assert sum(sim.counts.values()) == 256
    assert len(sim.raw_bitstrings) == 256
    assert set(sim.counts.keys()).issubset({"00", "11"})


def test_transpiler_rejects_unsupported_qir_instruction() -> None:
    transpiler = QirBaseToOpenQasmTranspiler()
    bad_qir = """
define i64 @ENTRYPOINT__main() #0 {
block_0:
  call void @__quantum__qis__reset__body(%Qubit* inttoptr (i64 0 to %Qubit*))
  ret i64 0
}
attributes #0 = { "entry_point" "qir_profiles"="base_profile" "required_num_qubits"="1" "required_num_results"="0" }
"""
    with pytest.raises(UnsupportedQirInstructionError, match="reset__body"):
        transpiler.transpile(bad_qir)
