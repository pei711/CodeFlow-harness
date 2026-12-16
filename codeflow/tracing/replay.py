"""执行轨迹录制与离线分支回放模块（stdlib-only，零外部依赖）。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class TrajectoryStep:
    step_index: int
    turn_id: str
    model_input_tokens: int
    model_output: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    constraints_preserved: list[str] = field(default_factory=list)
    latency_ms: int = 0
    status: str = "ok"


@dataclass
class TrajectoryRecord:
    trajectory_id: str
    session_key: str
    task_id: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    outcome: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BranchReplayDiff:
    fork_step: int
    prefix_reused_steps: int
    first_divergence_step: int | None
    tool_diffs: list[dict[str, Any]]
    token_delta: int
    constraint_delta: int
    original_outcome: str
    replayed_outcome: str
    classification: str


class TrajectoryRecorder:
    """录制结构化执行轨迹并支持 JSONL 持久化与读取。"""

    def __init__(
        self,
        trajectory_id: str,
        session_key: str,
        task_id: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._record = TrajectoryRecord(
            trajectory_id=trajectory_id,
            session_key=session_key,
            task_id=task_id,
            steps=[],
            outcome="unknown",
            metadata=dict(metadata or {}),
        )

    def record_step(self, step: TrajectoryStep) -> None:
        self._record.steps.append(step)

    def finalize(self, outcome: str) -> TrajectoryRecord:
        self._record.outcome = outcome
        return self._record

    @property
    def record(self) -> TrajectoryRecord:
        return self._record

    def save(self, path: Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        header = {
            "type": "header",
            "trajectory_id": self._record.trajectory_id,
            "session_key": self._record.session_key,
            "task_id": self._record.task_id,
            "outcome": self._record.outcome,
            "metadata": self._record.metadata,
        }
        lines = [json.dumps(header, ensure_ascii=False)]
        for step in self._record.steps:
            payload = {"type": "step", **asdict(step)}
            lines.append(json.dumps(payload, ensure_ascii=False))
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path) -> TrajectoryRecord:
        lines = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise ValueError(f"Empty trajectory file: {path}")
        header = json.loads(lines[0])
        if header.get("type") != "header":
            raise ValueError(f"Invalid trajectory header in {path}")
        steps: list[TrajectoryStep] = []
        for raw in lines[1:]:
            item = json.loads(raw)
            item.pop("type", None)
            steps.append(TrajectoryStep(**item))
        return TrajectoryRecord(
            trajectory_id=header["trajectory_id"],
            session_key=header["session_key"],
            task_id=header["task_id"],
            steps=steps,
            outcome=header.get("outcome", "unknown"),
            metadata=header.get("metadata", {}),
        )


def _clone_step(step: TrajectoryStep) -> TrajectoryStep:
    return TrajectoryStep(
        step_index=step.step_index,
        turn_id=step.turn_id,
        model_input_tokens=step.model_input_tokens,
        model_output=step.model_output,
        tool_calls=json.loads(json.dumps(step.tool_calls)),
        tool_results=json.loads(json.dumps(step.tool_results)),
        constraints_preserved=list(step.constraints_preserved),
        latency_ms=step.latency_ms,
        status=step.status,
    )


def _step_diverged(orig: TrajectoryStep, replayed: TrajectoryStep) -> bool:
    return (
        orig.tool_calls != replayed.tool_calls
        or orig.model_output != replayed.model_output
        or orig.status != replayed.status
        or orig.constraints_preserved != replayed.constraints_preserved
    )


def _classify_outcome(original: str, replayed: str, token_delta: int, constraint_delta: int) -> str:
    rank = {"failed": 0, "error": 0, "unknown": 1, "partial": 2, "passed": 3, "solved": 3}
    orig_rank = rank.get(original, 1)
    rep_rank = rank.get(replayed, 1)
    if rep_rank > orig_rank:
        return "improvement"
    if rep_rank < orig_rank:
        return "regression"
    if constraint_delta > 0 or (constraint_delta == 0 and token_delta < 0):
        return "improvement"
    if constraint_delta < 0:
        return "regression"
    return "equivalent"


class OfflineBranchReplayer:
    """锁死前缀观察，从指定中间步切出离线分支回放并对比定位退化。"""

    def replay_from(
        self,
        record: TrajectoryRecord,
        fork_step: int,
        branch_policy: Callable[[list[TrajectoryStep], TrajectoryStep], TrajectoryStep],
        *,
        outcome_evaluator: Callable[[list[TrajectoryStep]], str] | None = None,
    ) -> tuple[TrajectoryRecord, BranchReplayDiff]:
        total = len(record.steps)
        if fork_step < 0 or fork_step > total:
            raise ValueError(f"fork_step={fork_step} out of range [0, {total}]")

        replayed_steps: list[TrajectoryStep] = [_clone_step(s) for s in record.steps[:fork_step]]
        first_divergence: int | None = None
        tool_diffs: list[dict[str, Any]] = []

        for orig in record.steps[fork_step:]:
            new_step = branch_policy(list(replayed_steps), _clone_step(orig))
            replayed_steps.append(new_step)
            if first_divergence is None and _step_diverged(orig, new_step):
                first_divergence = orig.step_index
            if orig.tool_calls != new_step.tool_calls:
                tool_diffs.append(
                    {
                        "step_index": orig.step_index,
                        "original_tools": orig.tool_calls,
                        "replayed_tools": new_step.tool_calls,
                    }
                )

        orig_tokens = sum(s.model_input_tokens for s in record.steps)
        rep_tokens = sum(s.model_input_tokens for s in replayed_steps)
        token_delta = rep_tokens - orig_tokens

        orig_constraints = sum(len(s.constraints_preserved) for s in record.steps)
        rep_constraints = sum(len(s.constraints_preserved) for s in replayed_steps)
        constraint_delta = rep_constraints - orig_constraints

        replayed_outcome = (
            outcome_evaluator(replayed_steps) if outcome_evaluator is not None else record.outcome
        )
        classification = _classify_outcome(
            record.outcome,
            replayed_outcome,
            token_delta,
            constraint_delta,
        )

        replayed_record = TrajectoryRecord(
            trajectory_id=f"{record.trajectory_id}:fork@{fork_step}",
            session_key=record.session_key,
            task_id=record.task_id,
            steps=replayed_steps,
            outcome=replayed_outcome,
            metadata={**record.metadata, "fork_step": fork_step, "parent_trajectory_id": record.trajectory_id},
        )
        diff = BranchReplayDiff(
            fork_step=fork_step,
            prefix_reused_steps=fork_step,
            first_divergence_step=first_divergence,
            tool_diffs=tool_diffs,
            token_delta=token_delta,
            constraint_delta=constraint_delta,
            original_outcome=record.outcome,
            replayed_outcome=replayed_outcome,
            classification=classification,
        )
        return replayed_record, diff


__all__ = [
    "BranchReplayDiff",
    "OfflineBranchReplayer",
    "TrajectoryRecord",
    "TrajectoryRecorder",
    "TrajectoryStep",
]
