# AST Dependency Graph & Symbol-Fingerprint Memory Invalidation Report

- Generated at: `2026-12-15T14:09:54.689000+00:00`
- Command: `.venv/Scripts/python.exe scripts/eval_ast_memory_invalidation.py`
- Total deterministic scenarios: **100** (0 LLM tokens)

## Summary Metrics

| Metric | Measured Result |
| --- | --- |
| Stale memory interception rate | **60/60 (100.0%)** |
| Comment / whitespace / docstring false invalidation | **0/20 (0.0%)** |
| Sibling function edit false invalidation | **0/20 (0.0%)** |
| Cross-file alias caller Hit@3 | **20/20 (100.0%)** |
| Single-file incremental AST refresh P50 | **1.57 ms** |
| Single-file incremental AST refresh P95 | **2.164 ms** |

## Scenario Breakdown

- Signature changes intercepted: `20/20`
- Implementation body changes intercepted: `20/20`
- Symbol rename/delete intercepted: `20/20`
- Comment/formatting edits retained: `20/20`
- Sibling function edits retained: `20/20`
