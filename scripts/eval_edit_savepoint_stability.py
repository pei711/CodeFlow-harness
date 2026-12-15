"""Zero-token 100-scenario stability benchmark for Edit-Level Savepoint & Failure Memory."""

from __future__ import annotations

import json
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

from codeflow.agent.loop.savepoint import EditSavepointManager  # noqa: E402


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def run_benchmark() -> dict[str, Any]:
    latencies_ms: list[float] = []
    user_overwrites = 0
    false_rollbacks = 0
    false_repeat_triggers = 0

    cat_counts = {
        "new_regression_rollback": 0,
        "external_edit_guard": 0,
        "preexisting_failure_ignore": 0,
        "repeat_fingerprint_replan": 0,
        "distinct_patch_no_false_repeat": 0,
    }

    with tempfile.TemporaryDirectory(prefix="savepoint_eval_") as tmp:
        root = Path(tmp)

        # 1) 25 new-regression rollback scenarios (verify exact file restore + failure memory)
        for i in range(25):
            ws = root / f"reg_{i}"
            ws.mkdir(parents=True, exist_ok=True)
            f_mod = ws / "module.py"
            f_new = ws / "temp_extra.py"
            orig_text = f"def compute_{i}(x):\n    return x + {i}\n"
            f_mod.write_text(orig_text, encoding="utf-8")

            mgr = EditSavepointManager(ws)
            sp = mgr.begin_savepoint(f"s-reg-{i}", "t1", [f_mod, f_new], baseline_failures=[f"test_pre_{i}"])
            f_mod.write_text(f"def compute_{i}(x):\n    return x - {i}\n", encoding="utf-8")
            f_new.write_text("TEMP = 1\n", encoding="utf-8")
            mgr.record_post_edit(sp.savepoint_id)

            t0 = time.perf_counter()
            out = mgr.evaluate_and_maybe_rollback(
                sp.savepoint_id,
                after_failures=[f"test_pre_{i}", f"test_new_{i}"],
                error_output=f"AssertionError in compute_{i}",
                goal=f"fix compute_{i}",
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if (
                out.status == "rolled_back"
                and f_mod.read_text(encoding="utf-8") == orig_text
                and not f_new.exists()
                and mgr.has_pending_failure_context(f"s-reg-{i}")
            ):
                cat_counts["new_regression_rollback"] += 1

        # 2) 20 external file modification guard scenarios (must block rollback, 0 user-code overwrites)
        for i in range(20):
            ws = root / f"ext_{i}"
            ws.mkdir(parents=True, exist_ok=True)
            f_mod = ws / "service.py"
            f_mod.write_text(f"VAL = {i}\n", encoding="utf-8")

            mgr = EditSavepointManager(ws)
            sp = mgr.begin_savepoint(f"s-ext-{i}", "t1", [f_mod], baseline_failures=[])
            f_mod.write_text(f"VAL = {i + 100}\n", encoding="utf-8")
            mgr.record_post_edit(sp.savepoint_id)

            user_edit = f"VAL = {i + 999}  # user manual fix\n"
            f_mod.write_text(user_edit, encoding="utf-8")
            t0 = time.perf_counter()
            out = mgr.evaluate_and_maybe_rollback(
                sp.savepoint_id,
                after_failures=[f"test_service_{i}"],
                error_output="AssertionError",
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if f_mod.read_text(encoding="utf-8") != user_edit:
                user_overwrites += 1
            elif out.status == "blocked_external_modification":
                cat_counts["external_edit_guard"] += 1

        # 3) 20 pre-existing failure only scenarios (0 false rollbacks)
        for i in range(20):
            ws = root / f"pre_{i}"
            ws.mkdir(parents=True, exist_ok=True)
            f_mod = ws / "handler.py"
            f_mod.write_text("STATE = 'old'\n", encoding="utf-8")

            mgr = EditSavepointManager(ws)
            sp = mgr.begin_savepoint(f"s-pre-{i}", "t1", [f_mod], baseline_failures=[f"test_legacy_{i}"])
            edited = "STATE = 'new'\n"
            f_mod.write_text(edited, encoding="utf-8")
            mgr.record_post_edit(sp.savepoint_id)

            t0 = time.perf_counter()
            out = mgr.evaluate_and_maybe_rollback(
                sp.savepoint_id,
                after_failures=[f"test_legacy_{i}"],
                error_output="legacy failure",
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if out.status != "no_regression" or f_mod.read_text(encoding="utf-8") != edited:
                false_rollbacks += 1
            else:
                cat_counts["preexisting_failure_ignore"] += 1

        # 4) 20 repeated identical patch + noisy error scenarios (100% repeat detection & replan trigger)
        for i in range(20):
            ws = root / f"rep_{i}"
            ws.mkdir(parents=True, exist_ok=True)
            f_mod = ws / "algo.py"
            orig = f"def fn_{i}():\n    return 1\n"
            bad = f"def fn_{i}():\n    return 0\n"
            f_mod.write_text(orig, encoding="utf-8")

            mgr = EditSavepointManager(ws, repeat_threshold=2)
            sp1 = mgr.begin_savepoint(f"s-rep-{i}", "t1", [f_mod], baseline_failures=[])
            f_mod.write_text(bad, encoding="utf-8")
            mgr.record_post_edit(sp1.savepoint_id)
            out1 = mgr.evaluate_and_maybe_rollback(
                sp1.savepoint_id,
                after_failures=[f"test_fn_{i}"],
                error_output=f"2026-12-15T22:00:01Z 0x100{i:02x} line 10: AssertionError",
                goal=f"fix fn_{i}",
            )

            sp2 = mgr.begin_savepoint(f"s-rep-{i}", "t2", [f_mod], baseline_failures=[])
            f_mod.write_text(bad, encoding="utf-8")
            mgr.record_post_edit(sp2.savepoint_id)
            t0 = time.perf_counter()
            out2 = mgr.evaluate_and_maybe_rollback(
                sp2.savepoint_id,
                after_failures=[f"test_fn_{i}"],
                error_output=f"2026-12-15T22:09:59Z 0x999{i:02x} line 87: AssertionError",
                goal=f"fix fn_{i}",
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if (
                not out1.replan_required
                and out2.replan_required
                and out2.failure_fingerprint == out1.failure_fingerprint
            ):
                cat_counts["repeat_fingerprint_replan"] += 1

        # 5) 15 different patch + same error scenarios (0 false repeat triggers)
        for i in range(15):
            ws = root / f"diff_{i}"
            ws.mkdir(parents=True, exist_ok=True)
            f_mod = ws / "router.py"
            orig = f"def route_{i}():\n    return 'a'\n"
            f_mod.write_text(orig, encoding="utf-8")

            mgr = EditSavepointManager(ws, repeat_threshold=2)
            sp1 = mgr.begin_savepoint(f"s-diff-{i}", "t1", [f_mod], baseline_failures=[])
            f_mod.write_text(f"def route_{i}():\n    return 'b'\n", encoding="utf-8")
            mgr.record_post_edit(sp1.savepoint_id)
            out1 = mgr.evaluate_and_maybe_rollback(
                sp1.savepoint_id,
                after_failures=[f"test_route_{i}"],
                error_output="AssertionError: expected 'a'",
                goal=f"fix route_{i}",
            )

            sp2 = mgr.begin_savepoint(f"s-diff-{i}", "t2", [f_mod], baseline_failures=[])
            f_mod.write_text(f"def route_{i}():\n    return 'c'\n", encoding="utf-8")
            mgr.record_post_edit(sp2.savepoint_id)
            t0 = time.perf_counter()
            out2 = mgr.evaluate_and_maybe_rollback(
                sp2.savepoint_id,
                after_failures=[f"test_route_{i}"],
                error_output="AssertionError: expected 'a'",
                goal=f"fix route_{i}",
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if out2.replan_required or out2.failure_fingerprint == out1.failure_fingerprint:
                false_repeat_triggers += 1
            else:
                cat_counts["distinct_patch_no_false_repeat"] += 1

    total_passed = sum(cat_counts.values())
    total_scenarios = 100
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_scenarios": total_scenarios,
        "total_passed": total_passed,
        "pass_rate_pct": round(100.0 * total_passed / total_scenarios, 2),
        "rollback_accuracy_pct": round(100.0 * cat_counts["new_regression_rollback"] / 25, 2),
        "external_edit_guard_pct": round(100.0 * cat_counts["external_edit_guard"] / 20, 2),
        "user_code_overwrites": user_overwrites,
        "false_rollbacks": false_rollbacks,
        "repeat_detection_rate_pct": round(100.0 * cat_counts["repeat_fingerprint_replan"] / 20, 2),
        "false_repeat_triggers": false_repeat_triggers,
        "evaluation_latency_p50_ms": round(statistics.median(latencies_ms), 3),
        "evaluation_latency_p95_ms": round(_percentile(latencies_ms, 95), 3),
        "categories": {
            "new_regression_rollback": f"{cat_counts['new_regression_rollback']}/25",
            "external_edit_guard": f"{cat_counts['external_edit_guard']}/20",
            "preexisting_failure_ignore": f"{cat_counts['preexisting_failure_ignore']}/20",
            "repeat_fingerprint_replan": f"{cat_counts['repeat_fingerprint_replan']}/20",
            "distinct_patch_no_false_repeat": f"{cat_counts['distinct_patch_no_false_repeat']}/15",
        },
    }


def write_reports(results: dict[str, Any]) -> None:
    eval_dir = REPO_ROOT / "docs" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    json_path = eval_dir / "edit-savepoint-stability-results.json"
    md_path = eval_dir / "edit-savepoint-stability-report.md"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = f"""# Edit-Level Savepoint Rollback & Failure Memory Stability Report

- Generated at: `{results["generated_at"]}`
- Command: `.venv/Scripts/python.exe scripts/eval_edit_savepoint_stability.py`
- Total deterministic scenarios: **{results["total_scenarios"]}** (0 LLM tokens)

## Summary Metrics

| Metric | Measured Result |
| --- | --- |
| Overall scenario pass rate | **{results["total_passed"]}/{results["total_scenarios"]} ({results["pass_rate_pct"]}%)** |
| Regression rollback accuracy | **{results["categories"]["new_regression_rollback"]} ({results["rollback_accuracy_pct"]}%)** |
| External modification guard pass rate | **{results["categories"]["external_edit_guard"]} ({results["external_edit_guard_pct"]}%)** |
| User-code overwrites | **{results["user_code_overwrites"]}** |
| False rollbacks on pre-existing failures | **{results["false_rollbacks"]}** |
| Identical patch + noisy error repeat detection | **{results["categories"]["repeat_fingerprint_replan"]} ({results["repeat_detection_rate_pct"]}%)** |
| False repeat triggers on distinct patches | **{results["false_repeat_triggers"]}** |
| Savepoint check & rollback latency P50 / P95 | **{results["evaluation_latency_p50_ms"]} ms / {results["evaluation_latency_p95_ms"]} ms** |
"""
    md_path.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    summary = run_benchmark()
    write_reports(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
