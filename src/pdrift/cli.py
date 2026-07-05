"""pdrift command-line interface."""

from __future__ import annotations

import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from pdrift import config as config_mod
from pdrift import store
from pdrift.decorator import get_registry
from pdrift.jsondiff import Change, diff_json, is_long_string_change
from pdrift.runner import discover, run_suite
from pdrift.store import Snapshot, SnapshotSchemaError, read_snapshot

app = typer.Typer(
    add_completion=False,
    help="Snapshot/regression testing for LLM prompts.",
)


class _SafeStream(io.TextIOBase):
    """Text stream that never raises UnicodeEncodeError.

    Proxies the current ``sys.stdout`` by default (so test harnesses that swap
    stdout still capture output), or a fixed stream when given one. If the
    underlying stream can't encode a character (legacy cp1252 Windows console,
    redirected pipes), it degrades to replacement characters instead of
    crashing the report. See issue #1.
    """

    def __init__(self, stream=None):
        self._fixed = stream

    @property
    def _stream(self):
        return self._fixed if self._fixed is not None else sys.stdout

    @property
    def encoding(self) -> str:
        return getattr(self._stream, "encoding", None) or "utf-8"

    def write(self, text: str) -> int:
        try:
            return self._stream.write(text)
        except UnicodeEncodeError:
            enc = self.encoding
            degraded = text.encode(enc, errors="replace").decode(enc, errors="replace")
            return self._stream.write(degraded)

    def flush(self) -> None:
        flush = getattr(self._stream, "flush", None)
        if flush is not None:
            flush()

    def isatty(self) -> bool:
        isatty = getattr(self._stream, "isatty", None)
        return bool(isatty()) if isatty is not None else False


console = Console(file=_SafeStream())


def _version_callback(value: bool) -> None:
    if value:
        from pdrift import __version__

        console.print(f"pdrift {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        None, "--version", callback=_version_callback, is_eager=True,
        help="Show the pdrift version and exit.",
    ),
) -> None:
    """Snapshot testing for LLM prompts."""


def _no_suites_message(path: Path) -> str:
    return (
        f"No suites found in '{path}'.\n"
        "pdrift discovers @case-decorated functions in files matching "
        "pdrift_*.py or test_*.py.\n"
        "Point it at your suite directory, e.g.: pdrift check path/to/suites"
    )


def _discover_or_exit(path: Path) -> None:
    try:
        discover(path)
    except Exception as e:  # a user suite file failed to import
        console.print(
            f"[bold red]error:[/bold red] failed to import a suite file: "
            f"{escape(f'{type(e).__name__}: {e}')}"
        )
        raise typer.Exit(code=1)


# --- comparison ------------------------------------------------------------

# Per-case comparison verdicts.
IDENTICAL = "identical"    # exact match to a baseline sample, or same JSON values
TRIVIAL = "trivial"        # differs, but within threshold / noise floor
MEANINGFUL = "meaningful"  # more different from baselines than they are from each other
NEW = "new case"
MISSING = "missing case"
ERROR = "error"

DEFAULT_THRESHOLD = float(config_mod.DEFAULTS["threshold"])
TRUNCATE_AT = 200

_SENTINEL = object()


@dataclass
class CompareRow:
    id: str
    verdict: str
    similarity: Optional[float] = None
    noise_floor: Optional[float] = None
    base_output: Optional[str] = None   # closest baseline sample (for display)
    cur_output: Optional[str] = None
    json_changes: Optional[list[Change]] = None


def _try_json(text: str):
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return _SENTINEL


def _compare(
    baseline: Snapshot | None,
    current: Snapshot,
    threshold: float = DEFAULT_THRESHOLD,
    embed_fn: Optional[Callable] = None,
    cache=None,
    model_name: Optional[str] = None,
) -> list[CompareRow]:
    """Classify each case.

    Text cases: MEANINGFUL only if similarity(new, closest baseline sample)
    < min(noise floor, threshold), where the noise floor is the minimum
    pairwise similarity among the baseline samples (>= 2 samples required).
    JSON cases: structural diff instead of embeddings; long string values
    fall back to embedding similarity.
    """
    base_by_id = {c.id: c for c in baseline.cases} if baseline else {}
    cur_by_id = {c.id: c for c in current.cases}

    rows: list[CompareRow] = []
    embed_jobs: list[tuple[int, list[str], str]] = []  # (row idx, samples, current)
    json_jobs: list[tuple[int, list[Change]]] = []

    for cid, cur in cur_by_id.items():
        base = base_by_id.get(cid)
        cur_out = cur.outputs[0] if cur.outputs else ""
        if cur.status == "error":
            rows.append(CompareRow(
                cid, ERROR,
                base_output=base.outputs[0] if base and base.outputs else None,
                cur_output=cur_out,
            ))
            continue
        if base is None:
            rows.append(CompareRow(cid, NEW, cur_output=cur_out))
            continue
        if cur_out in base.outputs:
            # Exact match to a stored sample: no embedding needed.
            rows.append(CompareRow(cid, IDENTICAL, similarity=1.0,
                                   base_output=cur_out, cur_output=cur_out))
            continue

        cur_parsed = _try_json(cur_out)
        parsed_samples = [
            (s, p) for s, p in ((s, _try_json(s)) for s in base.outputs)
            if p is not _SENTINEL
        ]
        if cur_parsed is not _SENTINEL and parsed_samples:
            # JSON path: structural diff, no whole-output embedding.
            all_diffs = [(s, diff_json(p, cur_parsed)) for s, p in parsed_samples]
            if any(not d for _, d in all_diffs):
                # Same keys and values as some sample (formatting differences only).
                rows.append(CompareRow(cid, IDENTICAL, similarity=1.0,
                                       base_output=base.outputs[0], cur_output=cur_out))
                continue
            closest_sample, changes = min(all_diffs, key=lambda t: len(t[1]))
            rows.append(CompareRow(cid, MEANINGFUL, base_output=closest_sample,
                                   cur_output=cur_out, json_changes=changes))
            json_jobs.append((len(rows) - 1, changes))
        else:
            rows.append(CompareRow(cid, MEANINGFUL,
                                   base_output=base.outputs[0], cur_output=cur_out))
            embed_jobs.append((len(rows) - 1, list(base.outputs), cur_out))

    for cid, base in base_by_id.items():
        if cid not in cur_by_id:
            rows.append(CompareRow(
                cid, MISSING,
                base_output=base.outputs[0] if base.outputs else None,
            ))

    long_changes = [
        ch for _, changes in json_jobs for ch in changes if is_long_string_change(ch)
    ]

    if embed_jobs or long_changes:
        from pdrift import embed as embed_mod  # lazy: numpy/fastembed only when needed

        if embed_fn is None:
            resolved_model = model_name or config_mod.DEFAULTS["model"]

            def embed_fn(texts, _m=resolved_model):
                return embed_mod.embed_texts(texts, model_name=_m)

        if cache is None:
            cache = embed_mod.EmbeddingCache()

        # One batch for every text whose embedding isn't cached yet.
        to_embed: list[str] = []

        def want(text: str) -> None:
            if cache.get(embed_mod.text_hash(text)) is None and text not in to_embed:
                to_embed.append(text)

        for _, samples, cur_out in embed_jobs:
            for s in samples:
                want(s)
            want(cur_out)
        for ch in long_changes:
            want(ch.old)
            want(ch.new)
        if to_embed:
            vectors = embed_fn(to_embed)
            for text, vec in zip(to_embed, vectors):
                cache.put(embed_mod.text_hash(text), vec)

        def vec(text: str):
            return cache.get(embed_mod.text_hash(text))

        for idx, samples, cur_out in embed_jobs:
            sims = [(embed_mod.cosine(vec(cur_out), vec(s)), s) for s in samples]
            best, closest = max(sims, key=lambda t: t[0])
            floor = None
            if len(samples) >= 2:
                floor = min(
                    embed_mod.cosine(vec(samples[i]), vec(samples[j]))
                    for i in range(len(samples))
                    for j in range(i + 1, len(samples))
                )
            # The new output must be more different from the baselines than
            # the baselines are from each other.
            bar = min(floor, threshold) if floor is not None else threshold
            row = rows[idx]
            row.similarity = best
            row.noise_floor = floor
            row.base_output = closest
            row.verdict = MEANINGFUL if best < bar else TRIVIAL

        for ch in long_changes:
            sim = embed_mod.cosine(vec(ch.old), vec(ch.new))
            ch.similarity = sim
            ch.trivial = sim >= threshold

    for idx, changes in json_jobs:
        # Only-trivial long-string edits: the structure and short values held.
        rows[idx].verdict = (
            TRIVIAL if changes and all(ch.trivial for ch in changes) else MEANINGFUL
        )

    rows.sort(key=lambda r: r.id)
    return rows


# --- rendering ---------------------------------------------------------------

_COUNT_STYLE = {
    IDENTICAL: "green",
    TRIVIAL: "yellow",
    MEANINGFUL: "red",
    NEW: "cyan",
    MISSING: "red",
    ERROR: "red",
}


def _styled_count(verdict: str, n: int) -> str:
    if n == 0:
        return "[dim]0[/dim]"
    return f"[{_COUNT_STYLE[verdict]}]{n}[/{_COUNT_STYLE[verdict]}]"


def _trunc(text: Optional[str], limit: int = TRUNCATE_AT) -> str:
    text = text or ""
    if len(text) > limit:
        return text[:limit] + "..."
    return text


def _short_value(value) -> str:
    return _trunc(json.dumps(value, ensure_ascii=False), 40)


def _fmt_change(ch: Change) -> str:
    if ch.kind == "removed":
        return f"[red]- removed {escape(ch.path)}[/red]"
    if ch.kind == "added":
        return f"[green]+ added {escape(ch.path)}[/green]"
    if ch.similarity is not None:
        tag = "trivial" if ch.trivial else "below threshold"
        return (
            f"[yellow]~ {escape(ch.path)}: long string changed "
            f"(sim {ch.similarity:.4f}, {tag})[/yellow]"
        )
    return (
        f"[yellow]~ {escape(ch.path)}: "
        f"{escape(_short_value(ch.old))} -> {escape(_short_value(ch.new))}[/yellow]"
    )


def _fmt_diff(row: CompareRow) -> str:
    if row.json_changes is not None:
        return "\n".join(_fmt_change(ch) for ch in row.json_changes)
    return (
        f"[red]- {escape(_trunc(row.base_output))}[/red]\n"
        f"[green]+ {escape(_trunc(row.cur_output))}[/green]"
    )


def _fmt_opt(value: Optional[float]) -> str:
    return f"{value:.4f}" if value is not None else "-"


# --- commands --------------------------------------------------------------

@app.command()
def snapshot(
    path: Path = typer.Argument(Path("."), help="Directory to discover suites in."),
    samples: Optional[int] = typer.Option(
        None, "--samples", min=1,
        help="Runs per case; all sample outputs are stored in the baseline.",
    ),
) -> None:
    """Run all suites and write baselines."""
    cfg = config_mod.load_config()
    _discover_or_exit(path)
    registry = get_registry()
    if not registry:
        console.print(f"[yellow]{escape(_no_suites_message(path))}[/yellow]")
        raise typer.Exit(code=0)

    table = Table(title="pdrift snapshot")
    # overflow="fold": long suite names wrap instead of ellipsizing, so
    # `summarizer` and `summarizer_json` stay distinguishable (issue #3).
    table.add_column("suite", overflow="fold")
    table.add_column("cases", justify="right")
    table.add_column("samples", justify="right")
    table.add_column("ok", justify="right")
    table.add_column("errors", justify="right")
    table.add_column("baseline")

    fail = False
    for name, suite in registry.items():
        n, n_src = config_mod.resolve("samples", cfg, suite=name, flag_value=samples)
        n = int(n)
        try:
            snap = run_suite(suite, samples=n)
        except (ValueError, FileNotFoundError) as e:
            console.print(f"[bold red]error:[/bold red] {escape(str(e))}")
            fail = True
            continue
        store.write_snapshot(store.baseline_path(name), snap)
        n_ok = sum(1 for c in snap.cases if c.status == "ok")
        n_err = sum(1 for c in snap.cases if c.status == "error")
        table.add_row(
            name,
            str(len(snap.cases)),
            f"{n} ({n_src})",
            str(n_ok),
            str(n_err),
            str(store.baseline_path(name)),
        )

    console.print(table)
    if fail:
        raise typer.Exit(code=1)


@app.command()
def check(
    path: Path = typer.Argument(Path("."), help="Directory to discover suites in."),
    threshold: Optional[float] = typer.Option(
        None, "--threshold",
        help="Cosine similarity at/above which a changed output counts as trivial.",
    ),
) -> None:
    """Run all suites and bucket changes: identical / trivial / meaningful."""
    from pdrift import embed as embed_mod  # lazy: keep non-check commands light

    cfg = config_mod.load_config()
    _discover_or_exit(path)
    registry = get_registry()
    if not registry:
        console.print(f"[yellow]{escape(_no_suites_message(path))}[/yellow]")
        raise typer.Exit(code=0)

    summary = Table(title="pdrift check")
    # See issue #3: never ellipsize suite names.
    summary.add_column("suite", overflow="fold")
    for col in (IDENTICAL, TRIVIAL, MEANINGFUL, NEW, MISSING, ERROR):
        summary.add_column(col, justify="right")

    detail_tables: list[Table] = []
    fail = False

    for name, suite in registry.items():
        thr, thr_src = config_mod.resolve("threshold", cfg, suite=name, flag_value=threshold)
        thr = float(thr)
        model, _ = config_mod.resolve("model", cfg, suite=name)
        # Header line: effective threshold and where it came from.
        console.print(f"[dim]{name}: threshold {thr} (source: {escape(thr_src)})[/dim]")

        try:
            snap = run_suite(suite)  # check runs each case once
        except (ValueError, FileNotFoundError) as e:
            console.print(f"[bold red]error:[/bold red] {escape(str(e))}")
            fail = True
            continue

        bpath = store.baseline_path(name)
        baseline = None
        if bpath.exists():
            try:
                baseline = read_snapshot(bpath)
            except SnapshotSchemaError as e:
                console.print(f"[bold red]error:[/bold red] {escape(str(e))}")
                fail = True
                continue

        cache = embed_mod.EmbeddingCache(store.embeddings_path(name), model_name=model)
        rows = _compare(baseline, snap, threshold=thr, cache=cache, model_name=model)
        cache.save()

        # Persist this run (with scores) so `accept` can promote it.
        row_by_id = {r.id: r for r in rows}
        for c in snap.cases:
            r = row_by_id.get(c.id)
            if r is not None:
                c.similarity = r.similarity
                c.noise_floor = r.noise_floor
        store.write_snapshot(store.latest_path(name), snap)

        counts = {v: 0 for v in (IDENTICAL, TRIVIAL, MEANINGFUL, NEW, MISSING, ERROR)}
        for r in rows:
            counts[r.verdict] += 1
        summary.add_row(name, *(_styled_count(v, counts[v]) for v in counts))

        # A vanished case is treated as failure alongside meaningful/errors.
        if counts[MEANINGFUL] or counts[ERROR] or counts[MISSING]:
            fail = True

        m_rows = [r for r in rows if r.verdict == MEANINGFUL]
        if m_rows:
            dt = Table(title=f"meaningful changes - {name}")
            dt.add_column("case")
            dt.add_column("sim", justify="right")
            dt.add_column("noise floor", justify="right")
            dt.add_column("diff", overflow="fold")
            for r in m_rows:
                dt.add_row(r.id, _fmt_opt(r.similarity), _fmt_opt(r.noise_floor), _fmt_diff(r))
            detail_tables.append(dt)

    console.print(summary)
    for dt in detail_tables:
        console.print(dt)

    if fail:
        console.print("[bold red]Drift detected.[/bold red]")
        raise typer.Exit(code=1)
    console.print("[bold green]No meaningful drift.[/bold green]")
    raise typer.Exit(code=0)


@app.command()
def accept(
    path: Path = typer.Argument(Path("."), help="Directory to discover suites in."),
) -> None:
    """Promote the latest check run to the baseline for each suite."""
    _discover_or_exit(path)
    names = list(get_registry().keys())
    if not names:
        console.print(f"[yellow]{escape(_no_suites_message(path))}[/yellow]")
        raise typer.Exit(code=0)

    table = Table(title="pdrift accept")
    table.add_column("suite", overflow="fold")
    table.add_column("action")

    for name in names:
        lpath = store.latest_path(name)
        if not lpath.exists():
            table.add_row(name, "[red]no latest run — run `pdrift check` first[/red]")
            continue
        latest = read_snapshot(lpath)
        # Scores were measured against the *old* baseline — meaningless in the new one.
        for c in latest.cases:
            c.similarity = None
            c.noise_floor = None
        store.write_snapshot(store.baseline_path(name), latest)
        table.add_row(name, "[green]baseline updated[/green]")

    console.print(table)


def main() -> None:
    """Console-script entry point."""
    if sys.platform == "win32":
        # Legacy Windows consoles default to cp1252/cp437 and raise on real
        # LLM output (curly quotes, U+2011, emoji). Prefer UTF-8; anything
        # still unencodable degrades via _SafeStream instead of raising.
        for stream in (sys.stdout, sys.stderr):
            reconfigure = getattr(stream, "reconfigure", None)
            if reconfigure is not None:
                try:
                    reconfigure(encoding="utf-8", errors="replace")
                except (ValueError, OSError):
                    pass
    app()


if __name__ == "__main__":
    main()
