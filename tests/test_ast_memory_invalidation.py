"""Tests for AST dependency graph and symbol-fingerprint memory invalidation."""

from __future__ import annotations

import os
from pathlib import Path

from codeflow.context_engine.base import AssemblyContext
from codeflow.context_engine.code_index import AstDependencyGraph
from codeflow.context_engine.segments.memory import RelevantTurnMemorySegmentBuilder
from codeflow.context_engine.turn_summaries import TurnSummaryStore
from codeflow.memory_engine import TokenBudget


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    # Bump mtime explicitly so back-to-back writes on fast filesystems always differ.
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))


def test_comments_whitespace_and_docstrings_do_not_invalidate(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    service = ws / "pkg" / "service.py"
    _write(
        service,
        '''"""Original module doc."""
def calculate_price(price: float) -> float:
    return price * 0.9
''',
    )
    store = TurnSummaryStore(tmp_path / "state", workspace_root=ws)
    store.add(
        "s1",
        "t1",
        "Check pkg/service.py calculate_price",
        "calculate_price in pkg/service.py multiplies price by 0.9",
    )

    _write(
        service,
        '''"""Updated module docstring with extra notes."""

# Leading comment
def calculate_price(price: float) -> float:
    """Added function docstring."""
    # inline comment

    return (
        price * 0.9
    )
''',
    )
    hits, _ = store.retrieve("pkg/service.py calculate_price", limit=3)
    assert len(hits) == 1
    assert hits[0]["retrieval"]["validity"] == "valid"
    assert hits[0]["retrieval"]["filtered_stale_count"] == 0


def test_sibling_function_edit_preserves_untouched_symbol_memory(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    service = ws / "pkg" / "service.py"
    _write(
        service,
        """def alpha(x: int) -> int:
    return x + 1

def beta(y: int) -> int:
    return y * 2
""",
    )
    store = TurnSummaryStore(tmp_path / "state", workspace_root=ws)
    store.add("s1", "t1", "Review alpha in pkg/service.py", "alpha returns x + 1 in pkg/service.py")

    # Modify only beta, leave alpha intact.
    _write(
        service,
        """def alpha(x: int) -> int:
    return x + 1

def beta(y: int, factor: int = 3) -> int:
    return y * factor + 10
""",
    )
    hits, _ = store.retrieve("alpha pkg/service.py", limit=3)
    assert len(hits) == 1
    assert hits[0]["retrieval"]["validity"] == "valid"
    assert hits[0]["retrieval"]["filtered_stale_count"] == 0


def test_stale_signature_rename_and_delete_backfill_valid_candidates(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    mod = ws / "pkg" / "billing.py"
    _write(
        mod,
        """def compute_tax(amount: float) -> float:
    return amount * 0.1

def legacy_fee(amount: float) -> float:
    return amount * 0.05

def audit_note(note: str) -> str:
    return note.strip()
""",
    )
    store = TurnSummaryStore(tmp_path / "state", workspace_root=ws)
    store.add("s1", "t1", "How does compute_tax in pkg/billing.py work?", "compute_tax takes amount only")
    store.add("s1", "t2", "How does legacy_fee in pkg/billing.py work?", "legacy_fee computes 5% fee")
    store.add("s1", "t3", "How does audit_note in pkg/billing.py work?", "audit_note trims billing note")

    # Change compute_tax signature, delete legacy_fee, keep audit_note intact.
    _write(
        mod,
        """def compute_tax(amount: float, region: str) -> float:
    return amount * 0.1

def audit_note(note: str) -> str:
    return note.strip()
""",
    )
    hits, _ = store.retrieve("pkg/billing.py compute_tax legacy_fee audit_note", limit=2)
    assert len(hits) == 1
    assert "audit_note" in hits[0]["text"]
    assert hits[0]["retrieval"]["filtered_stale_count"] == 2

    # Deleting the file altogether should drop remaining file-bound memory.
    mod.unlink()
    hits_after_delete, _ = store.retrieve("pkg/billing.py audit_note", limit=2)
    assert hits_after_delete == []


def test_body_change_drops_implementation_memory_and_demotes_interface_memory(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    mod = ws / "pkg" / "discount.py"
    _write(
        mod,
        """def apply_discount(price: float) -> float:
    return price * 0.9
""",
    )
    graph = AstDependencyGraph(ws)
    impl_refs = graph.extract_code_refs("pkg/discount.py apply_discount", fact_scope="implementation")
    iface_refs = graph.extract_code_refs("pkg/discount.py apply_discount", fact_scope="interface")

    store = TurnSummaryStore(tmp_path / "state", workspace_root=ws)
    store.add("s1", "t1", "apply_discount implementation", "multiplies price by 0.9", code_refs=impl_refs)
    store.add("s1", "t2", "apply_discount interface", "takes price float and returns float", code_refs=iface_refs)

    _write(
        mod,
        """def apply_discount(price: float) -> float:
    return max(0.0, price * 0.8)
""",
    )
    hits, _ = store.retrieve("apply_discount price", limit=3)
    assert len(hits) == 1
    assert "apply_discount interface" in hits[0]["text"]
    assert hits[0]["retrieval"]["validity"] == "body_changed"
    assert hits[0]["retrieval"]["needs_reverify"] is True
    assert hits[0]["retrieval"]["filtered_stale_count"] == 1


async def test_cross_file_alias_dependency_and_segment_meta(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    _write(
        ws / "pkg" / "__init__.py",
        "",
    )
    _write(
        ws / "pkg" / "service.py",
        """def calc_total(price: float) -> float:
    return price
""",
    )
    _write(
        ws / "pkg" / "controller.py",
        """from pkg.service import calc_total as compute_alias

def handle(p: float) -> float:
    return compute_alias(p)
""",
    )
    _write(
        ws / "pkg" / "router.py",
        """from pkg.controller import handle

def dispatch(v: float) -> float:
    return handle(v)
""",
    )

    graph = AstDependencyGraph(ws)
    callers = graph.impacted_callers("pkg/service.py", "calc_total", max_hops=2)
    assert callers == ["pkg/controller.py", "pkg/router.py"]

    seg = RelevantTurnMemorySegmentBuilder(tmp_path / "state", workspace_root=ws)
    seg._store.add("s1", "t1", "Inspect pkg/service.py calc_total", "calc_total returns price")

    # Body-only change triggers impacted_callers surfacing without dropping interface memory.
    _write(
        ws / "pkg" / "service.py",
        """def calc_total(price: float) -> float:
    return round(price, 2)
""",
    )
    segment = await seg.build(
        AssemblyContext(
            session_key="s1",
            current_message="calc_total pkg/service.py",
            media=None,
            channel="cli",
            chat_id="c1",
            session_messages=[],
            budget=TokenBudget(100_000, 4_000, 2_000, 1_000, 93_000),
        )
    )
    assert segment.meta["relevant_turn_memory_hits"] == 1
    assert segment.meta["relevant_turn_memory_impacted_callers"] == ["pkg/controller.py", "pkg/router.py"]


def test_backward_compatibility_without_workspace_or_code_refs(tmp_path: Path) -> None:
    store = TurnSummaryStore(tmp_path / "state")
    store.add("s1", "t1", "Remember user preference", "User prefers concise pytest output")
    hits, _ = store.retrieve("concise pytest output", limit=3)
    assert len(hits) == 1
    assert "validity" not in hits[0]["retrieval"]
