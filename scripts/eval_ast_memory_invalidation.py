"""Zero-token 100-scenario stability benchmark for AST dependency graph & memory invalidation."""

from __future__ import annotations

import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codeflow.context_engine.code_index import AstDependencyGraph  # noqa: E402
from codeflow.context_engine.turn_summaries import TurnSummaryStore  # noqa: E402


def _write_bump(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _seed_workspace(ws: Path) -> None:
    # Copy real CodeFlow modules so the dependency graph operates on a realistic multi-file Python repo.
    src_root = REPO_ROOT / "codeflow" / "context_engine"
    dst_root = ws / "codeflow" / "context_engine"
    shutil.copytree(
        src_root,
        dst_root,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        dirs_exist_ok=True,
    )
    _write_bump(ws / "codeflow" / "__init__.py", "")


def run_benchmark() -> dict[str, Any]:
    latencies_ms: list[float] = []
    scenarios: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="ast_eval_") as tmp:
        base = Path(tmp)
        ws = base / "workspace"
        _seed_workspace(ws)
        graph = AstDependencyGraph(ws)
        graph.refresh_all()

        # 1) 20 function signature changes (stale -> must intercept)
        for i in range(20):
            mod = ws / "fixtures" / f"sig_mod_{i}.py"
            _write_bump(ws / "fixtures" / "__init__.py", "")
            _write_bump(
                mod,
                f'''"""Fixture {i}."""
def compute_metric_{i}(value: float) -> float:
    return value * 1.5

def helper_keep_{i}(flag: bool) -> bool:
    return not flag
''',
            )
            state_dir = base / f"state_sig_{i}"
            store = TurnSummaryStore(state_dir, workspace_root=ws)
            store.add(
                f"s-sig-{i}",
                "t1",
                f"Check fixtures/sig_mod_{i}.py compute_metric_{i}",
                f"compute_metric_{i} in fixtures/sig_mod_{i}.py accepts value only",
            )
            _write_bump(
                mod,
                f'''"""Fixture {i}."""
def compute_metric_{i}(value: float, scale: float = 1.0) -> float:
    return value * 1.5

def helper_keep_{i}(flag: bool) -> bool:
    return not flag
''',
            )
            t0 = time.perf_counter()
            graph.refresh_file(mod)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            hits, _ = store.retrieve(f"fixtures/sig_mod_{i}.py compute_metric_{i}", limit=3)
            intercepted = len(hits) == 0
            scenarios.append({"id": f"sig-{i:02d}", "category": "signature_change", "passed": intercepted})

        # 2) 20 implementation body logic changes on implementation-scoped memories (stale -> must intercept)
        for i in range(20):
            mod = ws / "fixtures" / f"body_mod_{i}.py"
            _write_bump(
                mod,
                f'''def evaluate_rule_{i}(score: int) -> str:
    return "pass" if score >= 60 else "fail"
''',
            )
            g_local = AstDependencyGraph(ws)
            refs = g_local.extract_code_refs(
                f"fixtures/body_mod_{i}.py evaluate_rule_{i}",
                fact_scope="implementation",
            )
            state_dir = base / f"state_body_{i}"
            store = TurnSummaryStore(state_dir, workspace_root=ws)
            store.add(
                f"s-body-{i}",
                "t1",
                f"Inspect fixtures/body_mod_{i}.py evaluate_rule_{i}",
                f"evaluate_rule_{i} checks threshold 60",
                code_refs=refs,
            )
            _write_bump(
                mod,
                f'''def evaluate_rule_{i}(score: int) -> str:
    return "pass" if score >= 80 else "fail"
''',
            )
            t0 = time.perf_counter()
            graph.refresh_file(mod)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            hits, _ = store.retrieve(f"evaluate_rule_{i} threshold", limit=3)
            intercepted = len(hits) == 0
            scenarios.append({"id": f"body-{i:02d}", "category": "body_logic_change", "passed": intercepted})

        # 3) 20 function rename/deletion with cross-file alias callers (stale -> must intercept + caller Hit@3)
        for i in range(20):
            pkg = ws / "alias_pkg" / f"case_{i}"
            _write_bump(ws / "alias_pkg" / "__init__.py", "")
            _write_bump(pkg / "__init__.py", "")
            svc = pkg / "service.py"
            ctrl = pkg / "controller.py"
            _write_bump(
                svc,
                f"""def process_order_{i}(order_id: int) -> int:
    return order_id + 1
""",
            )
            _write_bump(
                ctrl,
                f"""from alias_pkg.case_{i}.service import process_order_{i} as run_order_alias_{i}

def handle_request_{i}(order_id: int) -> int:
    return run_order_alias_{i}(order_id)
""",
            )
            graph.refresh_file(svc)
            graph.refresh_file(ctrl)
            state_dir = base / f"state_alias_{i}"
            store = TurnSummaryStore(state_dir, workspace_root=ws)
            store.add(
                f"s-alias-{i}",
                "t1",
                f"Trace alias_pkg/case_{i}/service.py process_order_{i}",
                f"process_order_{i} in alias_pkg/case_{i}/service.py handles order",
            )
            # Rename target symbol
            _write_bump(
                svc,
                f"""def execute_order_v2_{i}(order_id: int) -> int:
    return order_id + 1
""",
            )
            t0 = time.perf_counter()
            graph.refresh_file(svc)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            callers = graph.impacted_callers(svc, f"process_order_{i}", max_hops=2)
            expected_caller = f"alias_pkg/case_{i}/controller.py"
            caller_hit = expected_caller in callers[:3]
            hits, _ = store.retrieve(f"alias_pkg/case_{i}/service.py process_order_{i}", limit=3)
            intercepted = len(hits) == 0
            scenarios.append(
                {
                    "id": f"alias-{i:02d}",
                    "category": "rename_delete_alias",
                    "passed": intercepted,
                    "caller_hit_at_3": caller_hit,
                }
            )

        # 4) 20 comment / blank-line / formatting / docstring-only edits (valid -> 0 false invalidation)
        for i in range(20):
            mod = ws / "fixtures" / f"fmt_mod_{i}.py"
            _write_bump(
                mod,
                f'''"""Doc v1 for {i}."""
def stable_fn_{i}(x: int, y: int) -> int:
    return x + y
''',
            )
            state_dir = base / f"state_fmt_{i}"
            store = TurnSummaryStore(state_dir, workspace_root=ws)
            store.add(
                f"s-fmt-{i}",
                "t1",
                f"Check fixtures/fmt_mod_{i}.py stable_fn_{i}",
                f"stable_fn_{i} in fixtures/fmt_mod_{i}.py sums x and y",
            )
            _write_bump(
                mod,
                f'''"""Updated doc v2 for {i}."""

# Refactored formatting and comments only
def stable_fn_{i}(x: int, y: int) -> int:
    """Inline docstring added."""
    # extra comment

    return (
        x + y
    )
''',
            )
            t0 = time.perf_counter()
            graph.refresh_file(mod)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            hits, _ = store.retrieve(f"fixtures/fmt_mod_{i}.py stable_fn_{i}", limit=3)
            retained = len(hits) == 1 and hits[0]["retrieval"]["validity"] == "valid"
            scenarios.append({"id": f"fmt-{i:02d}", "category": "comment_format_only", "passed": retained})

        # 5) 20 sibling function edits in the same file (valid -> 0 false invalidation)
        for i in range(20):
            mod = ws / "fixtures" / f"sib_mod_{i}.py"
            _write_bump(
                mod,
                f"""def target_fn_{i}(n: int) -> int:
    return n * 2

def sibling_fn_{i}(m: int) -> int:
    return m + 1
""",
            )
            state_dir = base / f"state_sib_{i}"
            store = TurnSummaryStore(state_dir, workspace_root=ws)
            store.add(
                f"s-sib-{i}",
                "t1",
                f"Check fixtures/sib_mod_{i}.py target_fn_{i}",
                f"target_fn_{i} in fixtures/sib_mod_{i}.py doubles n",
            )
            _write_bump(
                mod,
                f"""def target_fn_{i}(n: int) -> int:
    return n * 2

def sibling_fn_{i}(m: int, offset: int = 5) -> int:
    return m + offset * 3
""",
            )
            t0 = time.perf_counter()
            graph.refresh_file(mod)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            hits, _ = store.retrieve(f"fixtures/sib_mod_{i}.py target_fn_{i}", limit=3)
            retained = len(hits) == 1 and hits[0]["retrieval"]["validity"] == "valid"
            scenarios.append({"id": f"sib-{i:02d}", "category": "sibling_edit", "passed": retained})

    stale_rows = [s for s in scenarios if s["category"] in {"signature_change", "body_logic_change", "rename_delete_alias"}]
    fmt_rows = [s for s in scenarios if s["category"] == "comment_format_only"]
    sib_rows = [s for s in scenarios if s["category"] == "sibling_edit"]
    alias_rows = [s for s in scenarios if s["category"] == "rename_delete_alias"]

    stale_intercepted = sum(1 for s in stale_rows if s["passed"])
    fmt_false_drops = sum(1 for s in fmt_rows if not s["passed"])
    sib_false_drops = sum(1 for s in sib_rows if not s["passed"])
    alias_caller_hits = sum(1 for s in alias_rows if s["caller_hit_at_3"])

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_scenarios": len(scenarios),
        "stale_scenarios": len(stale_rows),
        "stale_intercepted": stale_intercepted,
        "stale_interception_rate_pct": round(100.0 * stale_intercepted / len(stale_rows), 2),
        "comment_format_scenarios": len(fmt_rows),
        "comment_format_false_drops": fmt_false_drops,
        "comment_format_false_invalidation_rate_pct": round(100.0 * fmt_false_drops / len(fmt_rows), 2),
        "sibling_edit_scenarios": len(sib_rows),
        "sibling_edit_false_drops": sib_false_drops,
        "sibling_edit_false_invalidation_rate_pct": round(100.0 * sib_false_drops / len(sib_rows), 2),
        "alias_caller_scenarios": len(alias_rows),
        "alias_caller_hit_at_3": alias_caller_hits,
        "alias_caller_hit_at_3_pct": round(100.0 * alias_caller_hits / len(alias_rows), 2),
        "single_file_refresh_p50_ms": round(statistics.median(latencies_ms), 3),
        "single_file_refresh_p95_ms": round(_percentile(latencies_ms, 95), 3),
        "categories": {
            "signature_change": f"{sum(1 for s in scenarios if s['category'] == 'signature_change' and s['passed'])}/20",
            "body_logic_change": f"{sum(1 for s in scenarios if s['category'] == 'body_logic_change' and s['passed'])}/20",
            "rename_delete_alias": f"{sum(1 for s in scenarios if s['category'] == 'rename_delete_alias' and s['passed'])}/20",
            "comment_format_only": f"{sum(1 for s in fmt_rows if s['passed'])}/20",
            "sibling_edit": f"{sum(1 for s in sib_rows if s['passed'])}/20",
        },
    }
    return results


def write_reports(results: dict[str, Any]) -> None:
    eval_dir = REPO_ROOT / "docs" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    json_path = eval_dir / "ast-memory-invalidation-results.json"
    md_path = eval_dir / "ast-memory-invalidation-report.md"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = f"""# AST Dependency Graph & Symbol-Fingerprint Memory Invalidation Report

- Generated at: `{results["generated_at"]}`
- Command: `.venv/Scripts/python.exe scripts/eval_ast_memory_invalidation.py`
- Total deterministic scenarios: **{results["total_scenarios"]}** (0 LLM tokens)

## Summary Metrics

| Metric | Measured Result |
| --- | --- |
| Stale memory interception rate | **{results["stale_intercepted"]}/{results["stale_scenarios"]} ({results["stale_interception_rate_pct"]}%)** |
| Comment / whitespace / docstring false invalidation | **{results["comment_format_false_drops"]}/{results["comment_format_scenarios"]} ({results["comment_format_false_invalidation_rate_pct"]}%)** |
| Sibling function edit false invalidation | **{results["sibling_edit_false_drops"]}/{results["sibling_edit_scenarios"]} ({results["sibling_edit_false_invalidation_rate_pct"]}%)** |
| Cross-file alias caller Hit@3 | **{results["alias_caller_hit_at_3"]}/{results["alias_caller_scenarios"]} ({results["alias_caller_hit_at_3_pct"]}%)** |
| Single-file incremental AST refresh P50 | **{results["single_file_refresh_p50_ms"]} ms** |
| Single-file incremental AST refresh P95 | **{results["single_file_refresh_p95_ms"]} ms** |

## Scenario Breakdown

- Signature changes intercepted: `{results["categories"]["signature_change"]}`
- Implementation body changes intercepted: `{results["categories"]["body_logic_change"]}`
- Symbol rename/delete intercepted: `{results["categories"]["rename_delete_alias"]}`
- Comment/formatting edits retained: `{results["categories"]["comment_format_only"]}`
- Sibling function edits retained: `{results["categories"]["sibling_edit"]}`
"""
    md_path.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    summary = run_benchmark()
    write_reports(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
