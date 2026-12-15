import math
import re
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from domain.enums import OpenQasmVersion
from domain.errors import InvalidQirModuleError, UnsupportedQirInstructionError

_ATTRIBUTES_RE = re.compile(r"^attributes\s+#\d+\s*=\s*\{(?P<body>.+)\}\s*$")
_ATTR_KV_RE = re.compile(r'"(?P<key>[^"]+)"="(?P<value>[^"]+)"')
_ENTRY_START_RE = re.compile(
    r"^define\s+[^@]*@(?P<name>[A-Za-z0-9_.$]+)\([^)]*\)[^{]*\{\s*$"
)
_CALL_RE = re.compile(
    r"^\s*(?:tail\s+)?call\s+void\s+@(?P<fn>[A-Za-z0-9_.$]+)\((?P<args>.*)\)\s*$"
)
_LABEL_RE = re.compile(r"^[A-Za-z0-9_.$]+:\s*$")
_QUBIT_INTTOPTR_RE = re.compile(
    r"^%Qubit\*\s+inttoptr\s*\(\s*i64\s+(?P<idx>\d+)\s+to\s+%Qubit\*\s*\)$"
)
_QUBIT_NULL_RE = re.compile(r"^%Qubit\*\s+null$")
_RESULT_INTTOPTR_RE = re.compile(
    r"^%Result\*\s+inttoptr\s*\(\s*i64\s+(?P<idx>\d+)\s+to\s+%Result\*\s*\)$"
)
_RESULT_NULL_RE = re.compile(r"^%Result\*\s+null$")
_DOUBLE_RE = re.compile(
    r"^double\s+(?P<val>0x[0-9A-Fa-f]{16}|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)$"
)

_IGNORED_RUNTIME_CALLS = frozenset(
    {
        "__quantum__rt__initialize",
        "__quantum__rt__tuple_record_output",
        "__quantum__rt__array_record_output",
        "__quantum__rt__result_record_output",
    }
)

_SINGLE_QUBIT_GATES: Dict[str, str] = {
    "__quantum__qis__h__body": "h",
    "__quantum__qis__x__body": "x",
    "__quantum__qis__y__body": "y",
    "__quantum__qis__z__body": "z",
    "__quantum__qis__s__body": "s",
    "__quantum__qis__s__adj": "sdg",
    "__quantum__qis__t__body": "t",
    "__quantum__qis__t__adj": "tdg",
}

_ROTATION_GATES: Dict[str, str] = {
    "__quantum__qis__rx__body": "rx",
    "__quantum__qis__ry__body": "ry",
    "__quantum__qis__rz__body": "rz",
}

_TWO_QUBIT_GATES: Dict[str, str] = {
    "__quantum__qis__cx__body": "cx",
    "__quantum__qis__cnot__body": "cx",
    "__quantum__qis__cz__body": "cz",
    "__quantum__qis__swap__body": "swap",
}

_MEASURE_GATES = frozenset(
    {
        "__quantum__qis__m__body",
        "__quantum__qis__mz__body",
        "__quantum__qis__mresetz__body",
    }
)


@dataclass(frozen=True)
class TranspiledCircuit:
    qasm: str
    version: OpenQasmVersion
    num_qubits: int
    num_results: int
    gate_count: int


class QirBaseToOpenQasmTranspiler:
    def transpile(
        self,
        qir_ll: str,
        version: OpenQasmVersion = OpenQasmVersion.V2_0,
    ) -> TranspiledCircuit:
        num_qubits, num_results = self._parse_base_profile_metadata(qir_ll)
        body_lines = self._extract_entrypoint_body(qir_ll)
        statements: List[str] = []
        gate_count = 0

        for raw_line in body_lines:
            line = self._strip_llvm_comment(raw_line).strip()
            if not line or _LABEL_RE.match(line) or line.startswith("ret "):
                continue

            call_match = _CALL_RE.match(line)
            if call_match is None:
                raise UnsupportedQirInstructionError(
                    f"Unsupported non-call QIR instruction in Base profile: {line}"
                )

            fn_name = call_match.group("fn")
            raw_args = call_match.group("args").strip()

            if fn_name in _IGNORED_RUNTIME_CALLS:
                continue

            emitted = self._translate_call(
                fn_name=fn_name,
                args=self._split_args(raw_args),
                num_qubits=num_qubits,
                num_results=num_results,
                version=version,
            )
            statements.extend(emitted)
            gate_count += len(emitted)

        header = self._build_header(version, num_qubits, num_results)
        qasm = "\n".join(header + statements) + "\n"
        return TranspiledCircuit(
            qasm=qasm,
            version=version,
            num_qubits=num_qubits,
            num_results=num_results,
            gate_count=gate_count,
        )

    def _parse_base_profile_metadata(self, qir_ll: str) -> Tuple[int, int]:
        has_entry_point = False
        qir_profile: Optional[str] = None
        num_qubits: Optional[int] = None
        num_results: Optional[int] = None

        for raw_line in qir_ll.splitlines():
            match = _ATTRIBUTES_RE.match(raw_line.strip())
            if match is None:
                continue
            body = match.group("body")
            if '"entry_point"' not in body:
                continue
            has_entry_point = True
            kv_pairs = dict(_ATTR_KV_RE.findall(body))
            qir_profile = kv_pairs.get("qir_profiles")
            raw_qubits = kv_pairs.get("required_num_qubits")
            raw_results = kv_pairs.get("required_num_results")
            if raw_qubits is not None:
                num_qubits = int(raw_qubits)
            if raw_results is not None:
                num_results = int(raw_results)
            break

        if not has_entry_point:
            raise InvalidQirModuleError("QIR module is missing entry_point attributes")
        if qir_profile != "base_profile":
            raise UnsupportedQirInstructionError(
                f"Expected QIR base_profile, got: {qir_profile}"
            )
        if num_qubits is None or num_qubits <= 0:
            raise InvalidQirModuleError("QIR module has invalid required_num_qubits")
        if num_results is None or num_results < 0:
            raise InvalidQirModuleError("QIR module has invalid required_num_results")

        return num_qubits, num_results

    def _extract_entrypoint_body(self, qir_ll: str) -> List[str]:
        lines = qir_ll.splitlines()
        in_entry = False
        block_count = 0
        body: List[str] = []

        for raw_line in lines:
            stripped = raw_line.strip()
            if not in_entry:
                if _ENTRY_START_RE.match(stripped):
                    in_entry = True
                continue
            if stripped == "}":
                return body
            if _LABEL_RE.match(stripped):
                block_count += 1
                if block_count > 1:
                    raise UnsupportedQirInstructionError(
                        f"Multiple basic blocks are unsupported in Base profile: {stripped}"
                    )
            body.append(raw_line)

        raise InvalidQirModuleError("QIR module is missing a closed entrypoint function body")

    def _translate_call(
        self,
        fn_name: str,
        args: List[str],
        num_qubits: int,
        num_results: int,
        version: OpenQasmVersion,
    ) -> List[str]:
        if fn_name in _SINGLE_QUBIT_GATES:
            self._require_arity(fn_name, args, 1)
            q0 = self._parse_qubit_index(args[0], num_qubits)
            return [f"{_SINGLE_QUBIT_GATES[fn_name]} q[{q0}];"]

        if fn_name in _ROTATION_GATES:
            self._require_arity(fn_name, args, 2)
            theta = self._parse_double(args[0])
            q0 = self._parse_qubit_index(args[1], num_qubits)
            return [f"{_ROTATION_GATES[fn_name]}({self._format_angle(theta)}) q[{q0}];"]

        if fn_name in _TWO_QUBIT_GATES:
            self._require_arity(fn_name, args, 2)
            q0 = self._parse_qubit_index(args[0], num_qubits)
            q1 = self._parse_qubit_index(args[1], num_qubits)
            return [f"{_TWO_QUBIT_GATES[fn_name]} q[{q0}], q[{q1}];"]

        if fn_name == "__quantum__qis__rzz__body":
            self._require_arity(fn_name, args, 3)
            theta = self._parse_double(args[0])
            q0 = self._parse_qubit_index(args[1], num_qubits)
            q1 = self._parse_qubit_index(args[2], num_qubits)
            return [
                f"cx q[{q0}], q[{q1}];",
                f"rz({self._format_angle(theta)}) q[{q1}];",
                f"cx q[{q0}], q[{q1}];",
            ]

        if fn_name == "__quantum__qis__ccx__body":
            self._require_arity(fn_name, args, 3)
            q0 = self._parse_qubit_index(args[0], num_qubits)
            q1 = self._parse_qubit_index(args[1], num_qubits)
            q2 = self._parse_qubit_index(args[2], num_qubits)
            return [f"ccx q[{q0}], q[{q1}], q[{q2}];"]

        if fn_name in _MEASURE_GATES:
            self._require_arity(fn_name, args, 2)
            q0 = self._parse_qubit_index(args[0], num_qubits)
            r0 = self._parse_result_index(args[1], num_results)
            if version is OpenQasmVersion.V3_0:
                return [f"c[{r0}] = measure q[{q0}];"]
            return [f"measure q[{q0}] -> c[{r0}];"]

        raise UnsupportedQirInstructionError(f"Unsupported QIR intrinsic call: {fn_name}")

    def _build_header(
        self,
        version: OpenQasmVersion,
        num_qubits: int,
        num_results: int,
    ) -> List[str]:
        if version is OpenQasmVersion.V3_0:
            header = [
                "OPENQASM 3.0;",
                'include "stdgates.inc";',
                f"qubit[{num_qubits}] q;",
            ]
            if num_results > 0:
                header.append(f"bit[{num_results}] c;")
            return header

        header = [
            "OPENQASM 2.0;",
            'include "qelib1.inc";',
            f"qreg q[{num_qubits}];",
        ]
        if num_results > 0:
            header.append(f"creg c[{num_results}];")
        return header

    def _require_arity(self, fn_name: str, args: List[str], expected: int) -> None:
        if len(args) != expected:
            raise InvalidQirModuleError(
                f"Intrinsic {fn_name} expected {expected} arguments, got {len(args)}"
            )

    def _parse_qubit_index(self, token: str, num_qubits: int) -> int:
        stripped = token.strip()
        if _QUBIT_NULL_RE.match(stripped):
            idx = 0
        else:
            match = _QUBIT_INTTOPTR_RE.match(stripped)
            if match is None:
                raise UnsupportedQirInstructionError(
                    f"Unsupported dynamic or malformed qubit operand: {stripped}"
                )
            idx = int(match.group("idx"))
        if idx < 0 or idx >= num_qubits:
            raise InvalidQirModuleError(
                f"Qubit index {idx} out of bounds for required_num_qubits={num_qubits}"
            )
        return idx

    def _parse_result_index(self, token: str, num_results: int) -> int:
        stripped = token.strip()
        if _RESULT_NULL_RE.match(stripped):
            idx = 0
        else:
            match = _RESULT_INTTOPTR_RE.match(stripped)
            if match is None:
                raise UnsupportedQirInstructionError(
                    f"Unsupported dynamic or malformed result operand: {stripped}"
                )
            idx = int(match.group("idx"))
        if idx < 0 or idx >= num_results:
            raise InvalidQirModuleError(
                f"Result index {idx} out of bounds for required_num_results={num_results}"
            )
        return idx

    def _parse_double(self, token: str) -> float:
        match = _DOUBLE_RE.match(token.strip())
        if match is None:
            raise UnsupportedQirInstructionError(
                f"Unsupported non-constant double operand: {token.strip()}"
            )
        raw_val = match.group("val")
        if raw_val.startswith("0x"):
            raw_int = int(raw_val, 16)
            value = float(struct.unpack(">d", raw_int.to_bytes(8, "big"))[0])
        else:
            value = float(raw_val)
        if not math.isfinite(value):
            raise InvalidQirModuleError(f"Non-finite rotation angle: {raw_val}")
        return value

    def _format_angle(self, value: float) -> str:
        normalized = 0.0 if value == 0.0 else value
        return f"{normalized:.15g}"

    def _split_args(self, raw_args: str) -> List[str]:
        if not raw_args:
            return []
        parts: List[str] = []
        current: List[str] = []
        depth = 0
        for ch in raw_args:
            if ch == "(":
                depth += 1
                current.append(ch)
            elif ch == ")":
                depth -= 1
                current.append(ch)
            elif ch == "," and depth == 0:
                parts.append("".join(current).strip())
                current = []
            else:
                current.append(ch)
        if current:
            parts.append("".join(current).strip())
        return parts

    def _strip_llvm_comment(self, line: str) -> str:
        idx = line.find(";")
        if idx == -1:
            return line
        return line[:idx]
