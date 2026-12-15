"""AST dependency graph and symbol-fingerprint validation for code-aware memory."""

from __future__ import annotations

import ast
import hashlib
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".uv-cache",
    "dist",
    "build",
}

_PY_PATH_RE = re.compile(r"([A-Za-z0-9_./\\-]+\.py)\b")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_.]*)\b")


@dataclass(frozen=True)
class SymbolFingerprint:
    file_path: str
    qualname: str
    kind: str
    signature_hash: str
    body_hash: str
    lineno: int


@dataclass(frozen=True)
class CodeRef:
    file_path: str
    qualname: str
    signature_hash: str
    body_hash: str
    fact_scope: str = "interface"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CodeRef":
        return cls(
            file_path=str(data.get("file_path", "")).replace("\\", "/"),
            qualname=str(data.get("qualname", "")),
            signature_hash=str(data.get("signature_hash", "")),
            body_hash=str(data.get("body_hash", "")),
            fact_scope=str(data.get("fact_scope", "interface") or "interface"),
        )


@dataclass(frozen=True)
class ValidationResult:
    status: str
    is_stale: bool
    should_drop: bool
    score_multiplier: float
    impacted_callers: list[str] = field(default_factory=list)
    reason: str = ""


class _DocstringStripper(ast.NodeTransformer):
    """Strip leading docstrings from modules, classes, and functions before hashing."""

    @staticmethod
    def _strip_body(body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        node = self.generic_visit(node)
        assert isinstance(node, ast.Module)
        node.body = self._strip_body(node.body)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node = self.generic_visit(node)
        assert isinstance(node, ast.ClassDef)
        node.body = self._strip_body(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node = self.generic_visit(node)
        assert isinstance(node, ast.FunctionDef)
        node.body = self._strip_body(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node = self.generic_visit(node)
        assert isinstance(node, ast.AsyncFunctionDef)
        node.body = self._strip_body(node.body)
        return node


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _dump_list(nodes: list[ast.stmt]) -> str:
    return "|".join(ast.dump(stmt, include_attributes=False) for stmt in nodes)


def _compute_signature_hash(node: ast.AST) -> str:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        parts = [
            f"kind:{type(node).__name__}",
            f"args:{ast.dump(node.args, include_attributes=False)}",
            f"returns:{ast.dump(node.returns, include_attributes=False) if node.returns is not None else 'None'}",
        ]
        return _sha256_text(";".join(parts))
    if isinstance(node, ast.ClassDef):
        bases = "|".join(ast.dump(b, include_attributes=False) for b in node.bases)
        keywords = "|".join(ast.dump(k, include_attributes=False) for k in node.keywords)
        return _sha256_text(f"kind:ClassDef;bases:{bases};keywords:{keywords}")
    return _sha256_text(ast.dump(node, include_attributes=False))


def _compute_body_hash(node: ast.AST) -> str:
    stripped = _DocstringStripper().visit(ast.fix_missing_locations(node))
    body = getattr(stripped, "body", None)
    if isinstance(body, list):
        return _sha256_text(_dump_list(body))
    return _sha256_text(ast.dump(stripped, include_attributes=False))


def _normalize_rel_path(path: Path | str, root: Path) -> str:
    if isinstance(path, Path):
        try:
            rel = path.resolve().relative_to(root.resolve())
        except ValueError:
            rel = path
        return rel.as_posix()
    text = str(path).replace("\\", "/").lstrip("./")
    try:
        candidate = Path(text)
        if candidate.is_absolute():
            return candidate.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        pass
    return text


def _module_names_for_rel_path(rel_path: str) -> list[str]:
    posix = rel_path.replace("\\", "/")
    if not posix.endswith(".py"):
        return []
    stem = posix[:-3]
    parts = [p for p in stem.split("/") if p]
    if not parts:
        return []
    names = [".".join(parts)]
    if parts[-1] == "__init__" and len(parts) > 1:
        names.append(".".join(parts[:-1]))
    return names


class AstDependencyGraph:
    """Workspace-scoped Python AST symbol fingerprint & cross-file call dependency graph."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self._built = False
        self._file_stats: dict[str, tuple[int, str]] = {}
        self._module_to_file: dict[str, str] = {}
        self._symbols: dict[str, dict[str, SymbolFingerprint]] = {}
        self._forward_deps: dict[str, set[tuple[str, str]]] = {}
        self._symbol_callers: dict[tuple[str, str], set[str]] = {}
        self._file_callers: dict[str, set[str]] = {}

    def _iter_python_files(self) -> list[Path]:
        if not self.workspace_root.exists():
            return []
        files: list[Path] = []
        for path in self.workspace_root.rglob("*.py"):
            if any(part in _SKIP_DIRS for part in path.parts):
                continue
            if path.is_file():
                files.append(path)
        return sorted(files)

    def _register_module_paths(self, rel_files: list[str]) -> None:
        for rel in rel_files:
            for mod in _module_names_for_rel_path(rel):
                self._module_to_file[mod] = rel

    def _ensure_built(self) -> None:
        if self._built:
            return
        py_files = self._iter_python_files()
        rel_files = [_normalize_rel_path(p, self.workspace_root) for p in py_files]
        self._register_module_paths(rel_files)
        for rel in rel_files:
            self._index_single_file(rel, force=True)
        self._built = True

    def _clear_file_edges(self, rel_path: str) -> None:
        old_deps = self._forward_deps.pop(rel_path, set())
        for target_file, symbol_name in old_deps:
            if symbol_name:
                callers = self._symbol_callers.get((target_file, symbol_name))
                if callers is not None:
                    callers.discard(rel_path)
                    if not callers:
                        self._symbol_callers.pop((target_file, symbol_name), None)
            f_callers = self._file_callers.get(target_file)
            if f_callers is not None:
                f_callers.discard(rel_path)
                if not f_callers:
                    self._file_callers.pop(target_file, None)

    def _resolve_module(self, module_name: str | None, current_rel: str, level: int = 0) -> str | None:
        if level > 0:
            pkg_parts = current_rel.split("/")[:-1]
            up = max(0, level - 1)
            base_parts = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
            if module_name:
                candidates = [".".join([*base_parts, module_name]) if base_parts else module_name]
            else:
                candidates = [".".join(base_parts)] if base_parts else []
        elif module_name:
            candidates = [module_name]
        else:
            return None

        for cand in candidates:
            if cand in self._module_to_file:
                return self._module_to_file[cand]
            # Strip trailing attribute if caller did `from pkg.mod import fn` vs `import pkg.mod`
            parts = cand.split(".")
            while len(parts) > 1:
                parts.pop()
                prefix = ".".join(parts)
                if prefix in self._module_to_file:
                    return self._module_to_file[prefix]
        return None

    def _extract_symbols_and_deps(
        self, rel_path: str, source: str
    ) -> tuple[dict[str, SymbolFingerprint], set[tuple[str, str]]]:
        tree = ast.parse(source, filename=rel_path)
        stripped_tree = _DocstringStripper().visit(ast.parse(source, filename=rel_path))
        symbols: dict[str, SymbolFingerprint] = {}

        def collect_symbols(
            stmts: list[ast.stmt], stripped_stmts: list[ast.stmt], prefix: str = ""
        ) -> None:
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qual = f"{prefix}.{stmt.name}" if prefix else stmt.name
                    kind = "async_function" if isinstance(stmt, ast.AsyncFunctionDef) else "function"
                    sig_hash = _compute_signature_hash(stmt)
                    node_copy = _find_node_by_qualname(stripped_stmts, qual.split(".")[-1:])
                    body_nodes = getattr(node_copy, "body", None) if node_copy is not None else None
                    body_hash = (
                        _sha256_text(_dump_list(body_nodes))
                        if isinstance(body_nodes, list)
                        else _compute_body_hash(stmt)
                    )
                    symbols[qual] = SymbolFingerprint(
                        file_path=rel_path,
                        qualname=qual,
                        kind=kind,
                        signature_hash=sig_hash,
                        body_hash=body_hash,
                        lineno=getattr(stmt, "lineno", 1),
                    )
                    next_stripped = body_nodes if isinstance(body_nodes, list) else []
                    collect_symbols(stmt.body, next_stripped, qual)
                elif isinstance(stmt, ast.ClassDef):
                    qual = f"{prefix}.{stmt.name}" if prefix else stmt.name
                    sig_hash = _compute_signature_hash(stmt)
                    node_copy = _find_node_by_qualname(stripped_stmts, qual.split(".")[-1:])
                    body_nodes = getattr(node_copy, "body", None) if node_copy is not None else None
                    body_hash = (
                        _sha256_text(_dump_list(body_nodes))
                        if isinstance(body_nodes, list)
                        else _compute_body_hash(stmt)
                    )
                    symbols[qual] = SymbolFingerprint(
                        file_path=rel_path,
                        qualname=qual,
                        kind="class",
                        signature_hash=sig_hash,
                        body_hash=body_hash,
                        lineno=getattr(stmt, "lineno", 1),
                    )
                    next_stripped = body_nodes if isinstance(body_nodes, list) else []
                    collect_symbols(stmt.body, next_stripped, qual)

        collect_symbols(tree.body, stripped_tree.body)

        module_aliases: dict[str, str] = {}
        symbol_aliases: dict[str, tuple[str, str]] = {}
        deps: set[tuple[str, str]] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = self._resolve_module(alias.name, rel_path, 0)
                    if target and target != rel_path:
                        local = alias.asname or alias.name.split(".")[0]
                        module_aliases[local] = target
                        module_aliases[alias.name] = target
                        deps.add((target, ""))
            elif isinstance(node, ast.ImportFrom):
                base_target = self._resolve_module(node.module, rel_path, node.level or 0)
                for alias in node.names:
                    if alias.name == "*":
                        if base_target and base_target != rel_path:
                            deps.add((base_target, ""))
                        continue
                    local = alias.asname or alias.name
                    submod_name = f"{node.module}.{alias.name}" if node.module else alias.name
                    submod_target = self._resolve_module(submod_name, rel_path, node.level or 0)
                    if submod_target and submod_target != rel_path and (base_target is None or submod_target != base_target):
                        module_aliases[local] = submod_target
                        deps.add((submod_target, ""))
                    elif base_target and base_target != rel_path:
                        symbol_aliases[local] = (base_target, alias.name)
                        deps.add((base_target, alias.name))

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name):
                if func.id in symbol_aliases:
                    target_file, sym = symbol_aliases[func.id]
                    deps.add((target_file, sym))
            elif isinstance(func, ast.Attribute):
                chain = _attribute_chain(func)
                if chain:
                    root_name = chain[0]
                    attr_name = chain[-1]
                    dotted = ".".join(chain[:-1])
                    if dotted in module_aliases:
                        deps.add((module_aliases[dotted], attr_name))
                    elif root_name in module_aliases:
                        deps.add((module_aliases[root_name], attr_name))
                    elif root_name in symbol_aliases:
                        target_file, sym = symbol_aliases[root_name]
                        deps.add((target_file, f"{sym}.{attr_name}"))

        return symbols, deps

    def _index_single_file(self, rel_path: str, *, force: bool = False) -> bool:
        full_path = self.workspace_root / rel_path
        if not full_path.exists() or not full_path.is_file():
            existed = rel_path in self._symbols or rel_path in self._file_stats
            self._file_stats.pop(rel_path, None)
            self._symbols.pop(rel_path, None)
            self._clear_file_edges(rel_path)
            return existed

        stat = full_path.stat()
        mtime_ns = stat.st_mtime_ns
        cached = self._file_stats.get(rel_path)
        if not force and cached is not None and cached[0] == mtime_ns:
            return False

        try:
            source = full_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return False

        content_hash = _sha256_text(source)
        if not force and cached is not None and cached[1] == content_hash:
            self._file_stats[rel_path] = (mtime_ns, content_hash)
            return False

        self._register_module_paths([rel_path])
        try:
            symbols, deps = self._extract_symbols_and_deps(rel_path, source)
        except SyntaxError:
            self._file_stats[rel_path] = (mtime_ns, content_hash)
            return True

        self._clear_file_edges(rel_path)
        self._file_stats[rel_path] = (mtime_ns, content_hash)
        self._symbols[rel_path] = symbols
        self._forward_deps[rel_path] = deps
        for target_file, symbol_name in deps:
            self._file_callers.setdefault(target_file, set()).add(rel_path)
            if symbol_name:
                self._symbol_callers.setdefault((target_file, symbol_name), set()).add(rel_path)
        return True

    def refresh_file(self, file_path: Path | str) -> bool:
        """Incrementally re-index a single file and update reverse dependency edges."""
        self._ensure_built()
        rel = _normalize_rel_path(file_path, self.workspace_root)
        return self._index_single_file(rel, force=False)

    def refresh_all(self) -> None:
        """Refresh changed or newly created Python files across the workspace."""
        self._ensure_built()
        py_files = self._iter_python_files()
        current_rels = {_normalize_rel_path(p, self.workspace_root) for p in py_files}
        self._register_module_paths(sorted(current_rels))
        for deleted in list(self._file_stats):
            if deleted not in current_rels:
                self._index_single_file(deleted, force=True)
        for rel in sorted(current_rels):
            self._index_single_file(rel, force=False)

    def get_symbol(self, file_path: Path | str, qualname: str) -> SymbolFingerprint | None:
        self._ensure_built()
        rel = _normalize_rel_path(file_path, self.workspace_root)
        self._index_single_file(rel, force=False)
        return self._symbols.get(rel, {}).get(qualname)

    def list_symbols(self, file_path: Path | str) -> list[SymbolFingerprint]:
        self._ensure_built()
        rel = _normalize_rel_path(file_path, self.workspace_root)
        self._index_single_file(rel, force=False)
        return list(self._symbols.get(rel, {}).values())

    def impacted_callers(self, file_path: Path | str, qualname: str = "", max_hops: int = 2) -> list[str]:
        """Return sorted caller files up to `max_hops` away via reverse dependencies."""
        self._ensure_built()
        rel = _normalize_rel_path(file_path, self.workspace_root)
        if max_hops <= 0:
            return []

        direct: set[str] = set()
        if qualname:
            direct |= self._symbol_callers.get((rel, qualname), set())
            short = qualname.split(".")[-1]
            direct |= self._symbol_callers.get((rel, short), set())
        if not direct:
            direct |= self._file_callers.get(rel, set())

        visited: set[str] = set()
        queue: deque[tuple[str, int]] = deque((caller, 1) for caller in sorted(direct) if caller != rel)
        while queue:
            caller, hop = queue.popleft()
            if caller in visited or caller == rel:
                continue
            visited.add(caller)
            if hop < max_hops:
                for next_caller in sorted(self._file_callers.get(caller, set())):
                    if next_caller not in visited and next_caller != rel:
                        queue.append((next_caller, hop + 1))
        return sorted(visited)

    def extract_code_refs(self, text: str, *, fact_scope: str = "interface", max_refs: int = 8) -> list[dict[str, Any]]:
        """Detect workspace files and Python symbols mentioned in `text` and snapshot fingerprints."""
        self._ensure_built()
        if not text:
            return []

        all_files = sorted(self._symbols.keys())
        matched_files: list[str] = []
        for match in _PY_PATH_RE.findall(text):
            norm = match.replace("\\", "/").lstrip("./")
            if norm in self._symbols and norm not in matched_files:
                matched_files.append(norm)
                continue
            suffix_matches = [f for f in all_files if f.endswith("/" + norm) or f == norm]
            if len(suffix_matches) == 1 and suffix_matches[0] not in matched_files:
                matched_files.append(suffix_matches[0])

        tokens = set(_IDENT_RE.findall(text))
        refs: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        def _append_fp(fp: SymbolFingerprint) -> None:
            key = (fp.file_path, fp.qualname)
            if key in seen or len(refs) >= max_refs:
                return
            seen.add(key)
            refs.append(
                CodeRef(
                    file_path=fp.file_path,
                    qualname=fp.qualname,
                    signature_hash=fp.signature_hash,
                    body_hash=fp.body_hash,
                    fact_scope=fact_scope,
                ).to_dict()
            )

        for rel in matched_files:
            self._index_single_file(rel, force=False)
            file_syms = self._symbols.get(rel, {})
            named_in_file = [
                fp
                for qual, fp in file_syms.items()
                if qual in tokens or qual.split(".")[-1] in tokens
            ]
            if named_in_file:
                for fp in named_in_file:
                    _append_fp(fp)
            else:
                for fp in file_syms.values():
                    _append_fp(fp)

        return refs

    def validate_code_refs(
        self, refs: list[dict[str, Any]], *, drop_body_changed: bool = False
    ) -> ValidationResult:
        """Validate stored code references against current AST fingerprints on disk."""
        if not refs:
            return ValidationResult(
                status="valid",
                is_stale=False,
                should_drop=False,
                score_multiplier=1.0,
                impacted_callers=[],
                reason="no_code_refs",
            )

        self._ensure_built()
        hard_status: str | None = None
        hard_reason = ""
        body_changed = False
        body_drop = False
        impacted: set[str] = set()

        for raw in refs:
            if not isinstance(raw, dict):
                continue
            ref = CodeRef.from_dict(raw)
            if not ref.file_path or not ref.qualname:
                continue

            self._index_single_file(ref.file_path, force=False)
            full_path = self.workspace_root / ref.file_path
            if not full_path.exists():
                hard_status = hard_status or "file_deleted"
                hard_reason = hard_reason or f"missing file {ref.file_path}"
                impacted.update(self.impacted_callers(ref.file_path, ref.qualname, max_hops=2))
                continue

            current_fp = self._symbols.get(ref.file_path, {}).get(ref.qualname)
            if current_fp is None:
                hard_status = hard_status or "symbol_deleted"
                hard_reason = hard_reason or f"missing symbol {ref.file_path}:{ref.qualname}"
                impacted.update(self.impacted_callers(ref.file_path, ref.qualname, max_hops=2))
                continue

            if current_fp.signature_hash != ref.signature_hash:
                hard_status = "signature_changed"
                hard_reason = f"signature changed for {ref.file_path}:{ref.qualname}"
                impacted.update(self.impacted_callers(ref.file_path, ref.qualname, max_hops=2))
                continue

            if current_fp.body_hash != ref.body_hash:
                body_changed = True
                if drop_body_changed or ref.fact_scope == "implementation":
                    body_drop = True
                impacted.update(self.impacted_callers(ref.file_path, ref.qualname, max_hops=2))

        if hard_status is not None:
            return ValidationResult(
                status=hard_status,
                is_stale=True,
                should_drop=True,
                score_multiplier=0.0,
                impacted_callers=sorted(impacted),
                reason=hard_reason,
            )

        if body_changed:
            return ValidationResult(
                status="body_changed",
                is_stale=True,
                should_drop=body_drop,
                score_multiplier=0.0 if body_drop else 0.5,
                impacted_callers=sorted(impacted),
                reason="implementation body changed",
            )

        return ValidationResult(
            status="valid",
            is_stale=False,
            should_drop=False,
            score_multiplier=1.0,
            impacted_callers=[],
            reason="fingerprint_match",
        )


def _find_node_by_qualname(stmts: list[ast.stmt], parts: list[str]) -> ast.AST | None:
    if not parts:
        return None
    target = parts[0]
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.name == target:
            if len(parts) == 1:
                return stmt
            return _find_node_by_qualname(stmt.body, parts[1:])
    return None


def _attribute_chain(node: ast.Attribute) -> list[str] | None:
    parts: list[str] = [node.attr]
    cur: ast.AST = node.value
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


__all__ = [
    "AstDependencyGraph",
    "CodeRef",
    "SymbolFingerprint",
    "ValidationResult",
]
