# Edit-Level Savepoint Rollback & Failure Memory Stability Report

- Generated at: `2026-12-15T14:31:15.816739+00:00`
- Command: `.venv/Scripts/python.exe scripts/eval_edit_savepoint_stability.py`
- Total deterministic scenarios: **100** (0 LLM tokens)

## Summary Metrics

| Metric | Measured Result |
| --- | --- |
| Overall scenario pass rate | **100/100 (100.0%)** |
| Regression rollback accuracy | **25/25 (100.0%)** |
| External modification guard pass rate | **20/20 (100.0%)** |
| User-code overwrites | **0** |
| False rollbacks on pre-existing failures | **0** |
| Identical patch + noisy error repeat detection | **20/20 (100.0%)** |
| False repeat triggers on distinct patches | **0** |
| Savepoint check & rollback latency P50 / P95 | **0.911 ms / 9.017 ms** |
