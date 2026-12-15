"""Unit & integration tests for edit-level Savepoint rollback and failure memory."""

from __future__ import annotations

from pathlib import Path

from codeflow.agent.loop.main import AgentLoop
from codeflow.agent.loop.savepoint import EditSavepointManager
from codeflow.providers.base import LLMProvider, LLMResponse


class _DummyProvider(LLMProvider):
    def __init__(self) -> None:
        super().__init__(api_key="test")

    async def chat(self, messages, tools=None, model=None, max_tokens=4096, temperature=0.7,
                   reasoning_effort=None, tool_choice=None):
        return LLMResponse(content="ok", finish_reason="stop")

    def get_default_model(self) -> str:
        return "stub"


def test_new_regression_rolls_back_modified_and_created_files(tmp_path: Path) -> None:
    target = tmp_path / "pkg" / "calc.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    new_helper = tmp_path / "pkg" / "helper.py"

    mgr = EditSavepointManager(tmp_path)
    sp = mgr.begin_savepoint("s1", "t1", [target, new_helper], baseline_failures=["test_unrelated"])

    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    new_helper.write_text("BROKEN = True\n", encoding="utf-8")
    mgr.record_post_edit(sp.savepoint_id)

    outcome = mgr.evaluate_and_maybe_rollback(
        sp.savepoint_id,
        after_failures=["test_unrelated", "test_add_positive"],
        error_output="AssertionError: expected 5 got -1",
        goal="fix overflow",
    )
    assert outcome.status == "rolled_back"
    assert outcome.new_regressions == ["test_add_positive"]
    assert target.read_text(encoding="utf-8") == "def add(a, b):\n    return a + b\n"
    assert not new_helper.exists()
    assert outcome.failure_fingerprint is not None
    assert "test_add_positive" in outcome.failure_memory_block
    assert not outcome.replan_required


def test_preexisting_failures_alone_do_not_trigger_rollback(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")

    mgr = EditSavepointManager(tmp_path)
    sp = mgr.begin_savepoint("s1", "t1", [target], baseline_failures=["test_legacy"])
    target.write_text("x = 2\n", encoding="utf-8")
    mgr.record_post_edit(sp.savepoint_id)

    outcome = mgr.evaluate_and_maybe_rollback(sp.savepoint_id, after_failures=["test_legacy"])
    assert outcome.status == "no_regression"
    assert target.read_text(encoding="utf-8") == "x = 2\n"
    assert not mgr.has_pending_failure_context("s1")


def test_external_user_modification_blocks_rollback_with_zero_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "service.py"
    target.write_text("v = 1\n", encoding="utf-8")

    mgr = EditSavepointManager(tmp_path)
    sp = mgr.begin_savepoint("s1", "t1", [target], baseline_failures=[])
    target.write_text("v = 2  # agent edit\n", encoding="utf-8")
    mgr.record_post_edit(sp.savepoint_id)

    # External edit by user before rollback runs
    user_content = "v = 99  # user manual fix\n"
    target.write_text(user_content, encoding="utf-8")

    outcome = mgr.evaluate_and_maybe_rollback(
        sp.savepoint_id,
        after_failures=["test_service"],
        error_output="AssertionError",
    )
    assert outcome.status == "blocked_external_modification"
    assert outcome.conflict_files == ["service.py"]
    assert target.read_text(encoding="utf-8") == user_content


def test_repeat_failure_fingerprint_normalizes_noise_and_distinguishes_patches(tmp_path: Path) -> None:
    target = tmp_path / "core.py"
    target.write_text("def run():\n    return 1\n", encoding="utf-8")
    mgr = EditSavepointManager(tmp_path, repeat_threshold=2)

    # Attempt 1
    sp1 = mgr.begin_savepoint("s1", "t1", [target], baseline_failures=[])
    target.write_text("def run():\n    return 0\n", encoding="utf-8")
    mgr.record_post_edit(sp1.savepoint_id)
    out1 = mgr.evaluate_and_maybe_rollback(
        sp1.savepoint_id,
        after_failures=["test_run"],
        error_output="2026-12-15T22:30:01Z <obj at 0x7f001122> line 12: AssertionError: expected 1",
        goal="fix run",
    )
    assert out1.replan_required is False

    # Attempt 2: identical patch + same error with different timestamp/address/line number
    sp2 = mgr.begin_savepoint("s1", "t2", [target], baseline_failures=[])
    target.write_text("def run():\n    return 0\n", encoding="utf-8")
    mgr.record_post_edit(sp2.savepoint_id)
    out2 = mgr.evaluate_and_maybe_rollback(
        sp2.savepoint_id,
        after_failures=["test_run"],
        error_output="2026-12-15T22:31:45Z <obj at 0x7f0099aa> line 98: AssertionError: expected 1",
        goal="fix run",
    )
    assert out2.failure_fingerprint == out1.failure_fingerprint
    assert out2.replan_required is True
    assert "[Replan Required]" in out2.failure_memory_block

    # Attempt 3: different patch with same error -> distinct fingerprint, no false repeat trigger
    sp3 = mgr.begin_savepoint("s1", "t3", [target], baseline_failures=[])
    target.write_text("def run():\n    return -1\n", encoding="utf-8")
    mgr.record_post_edit(sp3.savepoint_id)
    out3 = mgr.evaluate_and_maybe_rollback(
        sp3.savepoint_id,
        after_failures=["test_run"],
        error_output="2026-12-15T22:32:00Z <obj at 0x7f00bbcc> line 55: AssertionError: expected 1",
        goal="fix run",
    )
    assert out3.failure_fingerprint != out1.failure_fingerprint
    assert out3.replan_required is False


def test_agent_loop_injects_savepoint_failure_memory_once(tmp_path: Path) -> None:
    target = tmp_path / "mod.py"
    target.write_text("ok = True\n", encoding="utf-8")
    agent = AgentLoop(provider=_DummyProvider(), workspace=tmp_path, max_iterations=1)

    sp = agent._savepoints.begin_savepoint("cli:c1", "t1", [target], baseline_failures=[])
    target.write_text("ok = False\n", encoding="utf-8")
    agent._savepoints.record_post_edit(sp.savepoint_id)
    agent._savepoints.evaluate_and_maybe_rollback(
        sp.savepoint_id,
        after_failures=["test_mod"],
        error_output="AssertionError: ok must be True",
        goal="keep ok true",
    )

    msgs = [{"role": "user", "content": "try fixing mod.py again"}]
    agent._inject_recovery_block("cli:c1", msgs)
    assert "[Savepoint Rollback" in msgs[0]["content"]
    assert "try fixing mod.py again" in msgs[0]["content"]
    assert not agent._savepoints.has_pending_failure_context("cli:c1")
