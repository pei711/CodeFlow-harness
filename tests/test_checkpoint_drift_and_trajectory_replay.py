from __future__ import annotations

from pathlib import Path

from codeflow.agent.loop.checkpoint import CheckpointService, IdempotentCheckpointStore
from codeflow.tracing.replay import (
    OfflineBranchReplayer,
    TrajectoryRecorder,
    TrajectoryStep,
)


def test_idempotent_step_checkpoint_and_clean_resume(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("print('v1')\n", encoding="utf-8")

    svc = CheckpointService(tmp_path)
    side_effect_calls = 0

    def run_side_effect(idem_key: str) -> dict:
        nonlocal side_effect_calls
        hit, cached = svc.get_cached_result("sess-1", idem_key)
        if hit:
            return cached
        side_effect_calls += 1
        res = {"patched": True, "seq": side_effect_calls}
        svc.record_step(
            "sess-1",
            step_index=1,
            idempotency_key=idem_key,
            tool_name="patch_file",
            tool_result=res,
            tracked_files=[target],
        )
        return res

    first = run_side_effect("turn1-step1")
    replayed = run_side_effect("turn1-step1")

    assert first == {"patched": True, "seq": 1}
    assert replayed == first
    assert side_effect_calls == 1

    resume = svc.verify_resume("sess-1")
    assert resume.can_resume is True
    assert resume.drift_detected is False
    assert resume.drifted_files == []
    assert resume.completed_keys == ("turn1-step1",)
    assert resume.last_step_index == 1


def test_checkpoint_resume_detects_workspace_drift(tmp_path: Path) -> None:
    file_a = tmp_path / "src" / "service.py"
    file_a.parent.mkdir(parents=True)
    file_a.write_text("def run(): return 1\n", encoding="utf-8")

    store = IdempotentCheckpointStore(tmp_path, tmp_path / ".codeflow" / "step-checkpoints")
    store.record_step(
        "sess-drift",
        step_index=0,
        idempotency_key="step-0",
        tool_name="edit",
        tool_result="ok",
        tracked_files=[file_a],
    )

    # External edit simulates workspace drift while paused
    file_a.write_text("def run(): return 999\n", encoding="utf-8")
    check = store.verify_resume("sess-drift")
    assert check.can_resume is False
    assert check.drift_detected is True
    assert check.drifted_files == ["src/service.py"]

    # Deleting a tracked file is also drift
    file_a.unlink()
    check_deleted = store.verify_resume("sess-drift")
    assert check_deleted.can_resume is False
    assert check_deleted.drift_detected is True
    assert check_deleted.drifted_files == ["src/service.py"]


def test_trajectory_recorder_roundtrip_and_offline_branch_replay(tmp_path: Path) -> None:
    rec = TrajectoryRecorder("traj-1", "sess-eval", "swe-01", metadata={"model": "test"})
    rec.record_step(
        TrajectoryStep(
            step_index=0,
            turn_id="t0",
            model_input_tokens=1000,
            model_output="read file",
            tool_calls=[{"name": "read", "args": {"path": "a.py"}}],
            constraints_preserved=["keep_api_compat", "no_new_deps"],
            latency_ms=120,
        )
    )
    rec.record_step(
        TrajectoryStep(
            step_index=1,
            turn_id="t1",
            model_input_tokens=1600,
            model_output="apply risky edit",
            tool_calls=[{"name": "edit", "args": {"mode": "overwrite"}}],
            constraints_preserved=["keep_api_compat"],
            latency_ms=250,
            status="failed",
        )
    )
    rec.record_step(
        TrajectoryStep(
            step_index=2,
            turn_id="t2",
            model_input_tokens=1800,
            model_output="give up",
            tool_calls=[],
            constraints_preserved=[],
            latency_ms=180,
            status="failed",
        )
    )
    rec.finalize("failed")

    out_file = rec.save(tmp_path / "traj-1.jsonl")
    loaded = TrajectoryRecorder.load(out_file)
    assert loaded.trajectory_id == "traj-1"
    assert len(loaded.steps) == 3
    assert loaded.outcome == "failed"

    seen_indices: list[int] = []

    def improved_policy(prefix: list[TrajectoryStep], orig: TrajectoryStep) -> TrajectoryStep:
        seen_indices.append(orig.step_index)
        if orig.step_index == 1:
            return TrajectoryStep(
                step_index=1,
                turn_id=orig.turn_id,
                model_input_tokens=1200,
                model_output="apply targeted fix",
                tool_calls=[{"name": "edit", "args": {"mode": "patch"}}],
                constraints_preserved=["keep_api_compat", "no_new_deps"],
                latency_ms=200,
                status="ok",
            )
        return TrajectoryStep(
            step_index=2,
            turn_id=orig.turn_id,
            model_input_tokens=1100,
            model_output="tests passed",
            tool_calls=[{"name": "pytest", "args": {}}],
            constraints_preserved=["keep_api_compat", "no_new_deps"],
            latency_ms=150,
            status="ok",
        )

    replayed, diff = OfflineBranchReplayer().replay_from(
        loaded,
        fork_step=1,
        branch_policy=improved_policy,
        outcome_evaluator=lambda steps: "passed" if all(s.status == "ok" for s in steps) else "failed",
    )

    assert seen_indices == [1, 2]  # prefix step 0 locked, never re-executed
    assert diff.prefix_reused_steps == 1
    assert diff.first_divergence_step == 1
    assert len(diff.tool_diffs) == 2
    assert diff.token_delta == (1000 + 1200 + 1100) - (1000 + 1600 + 1800)
    assert diff.constraint_delta == (2 + 2 + 2) - (2 + 1 + 0)
    assert diff.original_outcome == "failed"
    assert diff.replayed_outcome == "passed"
    assert diff.classification == "improvement"
    assert replayed.steps[0].model_output == "read file"

    # Regression detection check
    _, reg_diff = OfflineBranchReplayer().replay_from(
        replayed,
        fork_step=1,
        branch_policy=lambda _p, orig: TrajectoryStep(
            step_index=orig.step_index,
            turn_id=orig.turn_id,
            model_input_tokens=orig.model_input_tokens,
            model_output="broken",
            tool_calls=[],
            constraints_preserved=[],
            status="failed",
        ),
        outcome_evaluator=lambda _steps: "failed",
    )
    assert reg_diff.classification == "regression"
    assert reg_diff.first_divergence_step == 1
