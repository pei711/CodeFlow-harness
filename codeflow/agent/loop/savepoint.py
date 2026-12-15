"""Edit-level savepoints, regression rollback, and normalized failure memory."""

from __future__ import annotations

import difflib
import hashlib
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

_TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b")
_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")
_LINE_NUM_RE = re.compile(r"\bline\s+\d+\b", re.IGNORECASE)
_TEMP_PATH_RE = re.compile(r"(?:[A-Za-z]:)?(?:[/\\][^/\\\s]+)*[/\\](?:tmp|temp|pytest-[^/\\\s]+)[/\\][^\s:\"']+")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_rel(file_path: Path | str, root: Path) -> str:
    p = Path(file_path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()
    return str(file_path).replace("\\", "/").lstrip("./")


def _normalize_error_text(error_output: str) -> str:
    text = str(error_output or "").strip()
    if not text:
        return ""
    text = _TIMESTAMP_RE.sub("<TS>", text)
    text = _HEX_ADDR_RE.sub("<ADDR>", text)
    text = _LINE_NUM_RE.sub("line <N>", text)
    text = _TEMP_PATH_RE.sub("<TMP_PATH>", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


@dataclass
class FileSnapshot:
    rel_path: str
    existed: bool
    original_content: str | None
    original_hash: str | None
    post_edit_hash: str | None = None


@dataclass
class EditSavepoint:
    savepoint_id: str
    session_key: str
    turn_id: str
    baseline_failures: frozenset[str]
    snapshots: dict[str, FileSnapshot]
    created_at: float


@dataclass
class FailureRecord:
    fingerprint: str
    patch_hash: str
    error_hash: str
    new_regressions: list[str]
    patch_summary: str
    error_summary: str
    attempts: int = 1


@dataclass(frozen=True)
class RollbackOutcome:
    status: str
    new_regressions: list[str] = field(default_factory=list)
    restored_files: list[str] = field(default_factory=list)
    conflict_files: list[str] = field(default_factory=list)
    failure_fingerprint: str | None = None
    replan_required: bool = False
    failure_memory_block: str = ""


class EditSavepointManager:
    """Manages edit-level file snapshots, regression detection, safe rollback, and failure memory."""

    def __init__(self, workspace_root: Path, repeat_threshold: int = 2) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.repeat_threshold = max(1, int(repeat_threshold))
        self._savepoints: dict[str, EditSavepoint] = {}
        self._failure_records: dict[str, dict[str, FailureRecord]] = {}
        self._pending_failure_memory: dict[str, list[str]] = {}

    def _read_current(self, rel_path: str) -> tuple[bool, str | None, str | None]:
        full = self.workspace_root / rel_path
        if not full.exists() or not full.is_file():
            return False, None, None
        content = full.read_text(encoding="utf-8")
        return True, content, _sha256_text(content)

    def begin_savepoint(
        self,
        session_key: str,
        turn_id: str,
        target_files: Iterable[Path | str],
        baseline_failures: Iterable[str] = (),
    ) -> EditSavepoint:
        snapshots: dict[str, FileSnapshot] = {}
        for item in target_files:
            rel = _normalize_rel(item, self.workspace_root)
            existed, content, digest = self._read_current(rel)
            snapshots[rel] = FileSnapshot(
                rel_path=rel,
                existed=existed,
                original_content=content,
                original_hash=digest,
            )
        savepoint_id = f"sp-{uuid.uuid4().hex[:12]}"
        sp = EditSavepoint(
            savepoint_id=savepoint_id,
            session_key=session_key,
            turn_id=turn_id,
            baseline_failures=frozenset(baseline_failures),
            snapshots=snapshots,
            created_at=time.monotonic(),
        )
        self._savepoints[savepoint_id] = sp
        return sp

    def record_post_edit(self, savepoint_id: str) -> None:
        sp = self._savepoints.get(savepoint_id)
        if sp is None:
            raise KeyError(f"Unknown savepoint: {savepoint_id}")
        for rel, snap in sp.snapshots.items():
            _, _, digest = self._read_current(rel)
            snap.post_edit_hash = digest

    def evaluate_and_maybe_rollback(
        self,
        savepoint_id: str,
        after_failures: Iterable[str],
        error_output: str = "",
        goal: str = "",
    ) -> RollbackOutcome:
        sp = self._savepoints.get(savepoint_id)
        if sp is None:
            raise KeyError(f"Unknown savepoint: {savepoint_id}")

        new_regressions = sorted(set(after_failures) - set(sp.baseline_failures))
        if not new_regressions:
            return RollbackOutcome(status="no_regression")

        conflict_files: list[str] = []
        current_contents: dict[str, tuple[bool, str | None, str | None]] = {}
        for rel, snap in sp.snapshots.items():
            existed, content, current_hash = self._read_current(rel)
            current_contents[rel] = (existed, content, current_hash)
            expected_hash = snap.post_edit_hash if snap.post_edit_hash is not None else snap.original_hash
            if current_hash != expected_hash:
                conflict_files.append(rel)

        if conflict_files:
            return RollbackOutcome(
                status="blocked_external_modification",
                new_regressions=new_regressions,
                conflict_files=sorted(conflict_files),
            )

        diff_chunks: list[str] = []
        restored_files: list[str] = []
        for rel, snap in sorted(sp.snapshots.items()):
            _, cur_content, _ = current_contents[rel]
            before_lines = (snap.original_content or "").splitlines()
            after_lines = (cur_content or "").splitlines()
            diff_lines = list(
                difflib.unified_diff(
                    before_lines,
                    after_lines,
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    lineterm="",
                )
            )
            if diff_lines:
                diff_chunks.append("\n".join(diff_lines))

            full = self.workspace_root / rel
            if snap.existed:
                full.parent.mkdir(parents=True, exist_ok=True)
                full.write_text(snap.original_content or "", encoding="utf-8")
            elif full.exists():
                full.unlink()
            restored_files.append(rel)

        patch_text = "\n".join(diff_chunks)
        patch_hash = _sha256_text(patch_text)
        normalized_error = _normalize_error_text(error_output)
        error_hash = _sha256_text(normalized_error or "|".join(new_regressions))
        fingerprint = _sha256_text(f"{goal.strip()}\0{patch_hash}\0{error_hash}")[:16]

        session_records = self._failure_records.setdefault(sp.session_key, {})
        existing = session_records.get(fingerprint)
        if existing is not None:
            existing.attempts += 1
            record = existing
        else:
            record = FailureRecord(
                fingerprint=fingerprint,
                patch_hash=patch_hash,
                error_hash=error_hash,
                new_regressions=new_regressions,
                patch_summary=patch_text[:400],
                error_summary=(normalized_error or ", ".join(new_regressions))[:300],
                attempts=1,
            )
            session_records[fingerprint] = record

        replan_required = record.attempts >= self.repeat_threshold
        lines = [
            f"[Savepoint Rollback — failure_fingerprint={fingerprint} attempt={record.attempts}]",
            "Rolled back files: " + (", ".join(restored_files) if restored_files else "none"),
            "New regressions detected: " + ", ".join(new_regressions),
        ]
        if record.error_summary:
            lines.append("Normalized error: " + record.error_summary)
        if record.patch_summary:
            lines.append("Reverted patch:\n" + record.patch_summary)
        if replan_required:
            lines.append(
                "[Replan Required] Identical patch + error repeated; discard this approach and choose a new strategy."
            )
        block = "\n".join(lines)
        self._pending_failure_memory.setdefault(sp.session_key, []).append(block)

        return RollbackOutcome(
            status="rolled_back",
            new_regressions=new_regressions,
            restored_files=restored_files,
            failure_fingerprint=fingerprint,
            replan_required=replan_required,
            failure_memory_block=block,
        )

    def has_pending_failure_context(self, session_key: str) -> bool:
        return bool(self._pending_failure_memory.get(session_key))

    def peek_failure_context(self, session_key: str) -> str:
        blocks = self._pending_failure_memory.get(session_key)
        if not blocks:
            return ""
        return "\n\n".join(blocks)

    def pop_failure_context(self, session_key: str) -> str:
        blocks = self._pending_failure_memory.pop(session_key, None)
        if not blocks:
            return ""
        return "\n\n".join(blocks)


__all__ = [
    "EditSavepoint",
    "EditSavepointManager",
    "FailureRecord",
    "FileSnapshot",
    "RollbackOutcome",
]
