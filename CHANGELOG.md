# Changelog

## 0.1.1 - 2026-07-05

Bug-fix release from real-Azure dogfooding. No new features.

- Fixed: `pdrift check` crashed with `UnicodeEncodeError` on legacy Windows
  consoles (cp1252) when LLM output contained curly quotes, U+2011, em-dashes
  or emoji. stdout is now UTF-8 on Windows and unencodable characters degrade
  to replacements instead of raising (#1)
- Fixed: JSON lists of primitives now compare order-insensitively (as
  multisets) — a reordered array is no longer reported as changed; lists
  containing objects keep positional comparison (#6)
- Fixed: a JSON case whose only sub-changes are trivial (rephrased long
  strings above the similarity threshold, or now-ignored reorders) buckets as
  TRIVIAL instead of MEANINGFUL — exit code 0 (#2)
- Fixed: suite names are never ellipsized in report tables; similar names
  like `summarizer` / `summarizer_json` stay distinguishable (#3)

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
