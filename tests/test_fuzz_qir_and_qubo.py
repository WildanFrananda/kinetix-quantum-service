from typing import Dict, List, Tuple

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from domain.enums import OpenQasmVersion
from domain.errors import InvalidQirModuleError, UnsupportedQirInstructionError
from domain.qubo_model import QuboModel
from infrastructure.compiler.qir_transpiler import QirBaseToOpenQasmTranspiler


@settings(max_examples=50, deadline=None)
@given(
    num_vars=st.integers(min_value=2, max_value=5),
    raw_weights=st.lists(
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=15,
        max_size=15,
    ),
    offset=st.floats(
        min_value=-10.0,
        max_value=10.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_fuzz_qubo_to_ising_preserves_exact_energy_across_all_bitstrings(
    num_vars: int,
    raw_weights: List[float],
    offset: float,
) -> None:
    linear: Tuple[float, ...] = tuple(raw_weights[:num_vars])
    quadratic: Dict[Tuple[int, int], float] = {}
    cursor = num_vars
    for i in range(num_vars):
        for j in range(i + 1, num_vars):
            quadratic[(i, j)] = raw_weights[cursor]
            cursor += 1

    qubo = QuboModel(
        num_variables=num_vars,
        linear=linear,
        quadratic=quadratic,
        constant_offset=offset,
    )
    ising = qubo.to_ising_hamiltonian()
    for mask in range(1 << num_vars):
        bitstring = format(mask, f"0{num_vars}b")
        qubo_energy = qubo.evaluate_bitstring(bitstring)
        ising_energy = ising.energy_of_bitstring(bitstring)
        assert qubo_energy == pytest.approx(ising_energy, abs=1e-9)


@settings(max_examples=60, deadline=None)
@given(raw_ir=st.text(min_size=0, max_size=400))
def test_fuzz_qir_transpiler_rejects_malformed_ir_cleanly(raw_ir: str) -> None:
    transpiler = QirBaseToOpenQasmTranspiler()
    try:
        output = transpiler.transpile(raw_ir, version=OpenQasmVersion.V2_0)
    except (InvalidQirModuleError, UnsupportedQirInstructionError):
        return
    assert "OPENQASM 2.0;" in output.qasm
