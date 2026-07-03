# Changelog

## 0.1.0 - 2026-07-03

First working release (replaces the 0.0.1 placeholder).

- `@case(inputs="cases.jsonl")` decorator registers prompt functions as suites
- `pdrift snapshot` / `pdrift check` / `pdrift accept` CLI with rich reports
- Three-tier semantic comparison: **identical** (exact match, no embedding
  computed), **trivial** (cosine similarity above threshold), **meaningful**
  (below threshold) — exit code 1 only on meaningful changes or errors
- Local embeddings via fastembed (BAAI/bge-small-en-v1.5, ONNX) — no API key,
  no network calls at check time, lazy-loaded so imports stay fast
- Multi-sample baselines (`pdrift snapshot --samples N`) with a per-case
  **noise floor**: a change is flagged only if the new output is more
  different from the baseline samples than they are from each other
- JSON structural diff: key added/removed/value changed with dotted paths;
  long string values fall back to embedding similarity
- Per-suite embedding cache (`.pdrift/<suite>/embeddings.npy`), invalidated
  automatically when the embedding model changes
- `pdrift.toml` config (global + per-suite), precedence: CLI flag >
  `[suite.X]` > global > default; report shows the effective value and source
- pytest plugin: `pytest --pdrift` runs each case as a pytest test
- Snapshot schema versioning with clear re-snapshot messages (current: v2)
