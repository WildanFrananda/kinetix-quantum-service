import ast
import io
import sys
import tokenize
from pathlib import Path
from typing import List, Set

_SCAN_DIRS = ("domain", "application", "infrastructure", "tests", "scripts")
_SKIP_PREFIX = Path("infrastructure/grpc/generated")

_STDLIB_MODULES: Set[str] = set(sys.stdlib_module_names)


def _iter_python_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for folder in _SCAN_DIRS:
        base = root / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(root)
            if _SKIP_PREFIX in rel.parents or rel == _SKIP_PREFIX:
                continue
            files.append(path)
    return files


def _check_comments(path: Path, rel: Path) -> List[str]:
    violations: List[str] = []
    source = path.read_text(encoding="utf-8")
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            violations.append(
                f"{rel}:{token.start[0]}: comment is forbidden by house style"
            )
    return violations


def _check_ast_rules(path: Path, rel: Path) -> List[str]:
    violations: List[str] = []
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(rel))
    top_layer = rel.parts[0]

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            top_pkg = module.split(".")[0]
            for alias in node.names:
                if module == "typing" and alias.name == "Any":
                    violations.append(
                        f"{rel}:{node.lineno}: typing.Any is forbidden"
                    )
            violations.extend(_check_layer_import(rel, node.lineno, top_layer, top_pkg))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top_pkg = alias.name.split(".")[0]
                violations.extend(
                    _check_layer_import(rel, node.lineno, top_layer, top_pkg)
                )
    return violations


def _check_layer_import(
    rel: Path,
    lineno: int,
    top_layer: str,
    imported_pkg: str,
) -> List[str]:
    if not imported_pkg or imported_pkg in _STDLIB_MODULES:
        return []
    if top_layer == "domain" and imported_pkg != "domain":
        return [
            f"{rel}:{lineno}: domain layer may only import stdlib or domain, got '{imported_pkg}'"
        ]
    if top_layer == "application" and imported_pkg not in ("domain", "application"):
        return [
            f"{rel}:{lineno}: application layer may only import stdlib, domain, or application, got '{imported_pkg}'"
        ]
    return []


def main() -> int:
    root = Path.cwd()
    violations: List[str] = []
    for path in _iter_python_files(root):
        rel = path.relative_to(root)
        violations.extend(_check_comments(path, rel))
        violations.extend(_check_ast_rules(path, rel))

    if violations:
        for item in violations:
            print(item, file=sys.stderr)
        return 1
    print("House-style and hexagonal boundary checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
