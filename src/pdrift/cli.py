"""pdrift command-line interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from pdrift import store
from pdrift.runner import run_all
from pdrift.store import Snapshot, SnapshotSchemaError, read_snapshot

app = typer.Typer(
    add_completion=False,
    help="Snapshot/regression testing for LLM prompts.",
)
console = Console()


# --- comparison ------------------------------------------------------------

# Per-case comparison verdicts.
IDENTICAL = "identical"    # exact string match (no embedding computed)
TRIVIAL = "trivial"        # differs, but cosine similarity >= threshold
MEANINGFUL = "meaningful"  # differs, cosine similarity < threshold
NEW = "new case"
MISSING = "missing case"
ERROR = "error"

DEFAULT_THRESHOLD = 0.90
TRUNCATE_AT = 200


@dataclass
class CompareRow:
    id: str
    verdict: str
    similarity: Optional[float]
    base_output: Optional[str]
    cur_output: Optional[str]


def _compare(
    baseline: Snapshot | None,
    current: Snapshot,
    threshold: float = DEFAULT_THRESHOLD,
    embed_fn: Optional[Callable] = None,
    cache=None,
) -> list[CompareRow]:
    """Classify each case; embeddings are computed only for non-identical ok cases."""
    base_by_id = {c.id: c for c in baseline.cases} if baseline else {}
    cur_by_id = {c.id: c for c in current.cases}

    rows: list[CompareRow] = []
    pending: list[tuple[int, str, str]] = []  # (row index, baseline text, current text)

    for cid, cur in cur_by_id.items():
        base = base_by_id.get(cid)
        if cur.status == "error":
            rows.append(CompareRow(cid, ERROR, None, base.output if base else None, cur.output))
        elif base is None:
            rows.append(CompareRow(cid, NEW, None, None, cur.output))
        elif cur.output == base.output:
            # Exact match: skip embedding entirely.
            rows.append(CompareRow(cid, IDENTICAL, 1.0, base.output, cur.output))
        else:
            rows.append(CompareRow(cid, MEANINGFUL, None, base.output, cur.output))
            pending.append((len(rows) - 1, base.output, cur.output))

    for cid, base in base_by_id.items():
        if cid not in cur_by_id:
            rows.append(CompareRow(cid, MISSING, None, base.output, None))

    if pending:
        from pdrift import embed as embed_mod  # lazy: numpy/fastembed only when needed

        if embed_fn is None:
            embed_fn = embed_mod.embed_texts
        if cache is None:
            cache = embed_mod.EmbeddingCache()

        # One batch for every text whose embedding isn't cached yet.
        to_embed: list[str] = []
        for _, base_text, cur_text in pending:
            for text in (base_text, cur_text):
                if cache.get(embed_mod.text_hash(text)) is None and text not in to_embed:
                    to_embed.append(text)
        if to_embed:
            vectors = embed_fn(to_embed)
            for text, vec in zip(to_embed, vectors):
                cache.put(embed_mod.text_hash(text), vec)

        for idx, base_text, cur_text in pending:
            sim = embed_mod.cosine(
                cache.get(embed_mod.text_hash(base_text)),
                cache.get(embed_mod.text_hash(cur_text)),
            )
            rows[idx].similarity = sim
            rows[idx].verdict = TRIVIAL if sim >= threshold else MEANINGFUL

    rows.sort(key=lambda r: r.id)
    return rows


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


def _trunc(text: Optional[str]) -> str:
    text = text or ""
    if len(text) > TRUNCATE_AT:
        return text[:TRUNCATE_AT] + "…"
    return text


# --- commands --------------------------------------------------------------

@app.command()
def snapshot(
    path: Path = typer.Argument(Path("."), help="Directory to discover suites in."),
) -> None:
    """Run all suites and write baselines."""
    snapshots = run_all(path)
    if not snapshots:
        console.print("[yellow]No suites found.[/yellow]")
        raise typer.Exit(code=0)

    table = Table(title="pdrift snapshot")
    table.add_column("suite")
    table.add_column("cases", justify="right")
    table.add_column("ok", justify="right")
    table.add_column("errors", justify="right")
    table.add_column("baseline")

    for name, snap in snapshots.items():
        store.write_snapshot(store.baseline_path(name), snap)
        n_ok = sum(1 for c in snap.cases if c.status == "ok")
        n_err = sum(1 for c in snap.cases if c.status == "error")
        table.add_row(
            name,
            str(len(snap.cases)),
            str(n_ok),
            str(n_err),
            str(store.baseline_path(name)),
        )

    console.print(table)


@app.command()
def check(
    path: Path = typer.Argument(Path("."), help="Directory to discover suites in."),
    threshold: float = typer.Option(
        DEFAULT_THRESHOLD,
        "--threshold",
        help="Cosine similarity at/above which a changed output counts as trivial.",
    ),
) -> None:
    """Run all suites and bucket changes: identical / trivial / meaningful."""
    from pdrift import embed as embed_mod  # lazy: keep non-check commands light

    snapshots = run_all(path)
    if not snapshots:
        console.print("[yellow]No suites found.[/yellow]")
        raise typer.Exit(code=0)

    summary = Table(title=f"pdrift check (threshold {threshold})")
    summary.add_column("suite")
    for col in (IDENTICAL, TRIVIAL, MEANINGFUL, NEW, MISSING, ERROR):
        summary.add_column(col, justify="right")

    detail_tables: list[Table] = []
    fail = False

    for name, snap in snapshots.items():
        bpath = store.baseline_path(name)
        baseline = None
        if bpath.exists():
            try:
                baseline = read_snapshot(bpath)
            except SnapshotSchemaError as e:
                console.print(f"[bold red]error:[/bold red] {escape(str(e))}")
                fail = True
                continue

        cache = embed_mod.EmbeddingCache(store.embeddings_path(name))
        rows = _compare(baseline, snap, threshold=threshold, cache=cache)
        cache.save()

        # Persist this run (with similarity scores) so `accept` can promote it.
        sim_by_id = {r.id: r.similarity for r in rows}
        for c in snap.cases:
            c.similarity = sim_by_id.get(c.id)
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
            dt.add_column("baseline vs current", overflow="fold")
            for r in m_rows:
                diff = (
                    f"[red]- {escape(_trunc(r.base_output))}[/red]\n"
                    f"[green]+ {escape(_trunc(r.cur_output))}[/green]"
                )
                dt.add_row(r.id, f"{r.similarity:.4f}" if r.similarity is not None else "-", diff)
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
    # Discover suites so we know which ones exist (populates the registry).
    from pdrift.runner import discover
    from pdrift.decorator import get_registry

    discover(path)
    names = list(get_registry().keys())
    if not names:
        console.print("[yellow]No suites found.[/yellow]")
        raise typer.Exit(code=0)

    table = Table(title="pdrift accept")
    table.add_column("suite")
    table.add_column("action")

    for name in names:
        lpath = store.latest_path(name)
        if not lpath.exists():
            table.add_row(name, "[red]no latest run — run `pdrift check` first[/red]")
            continue
        latest = read_snapshot(lpath)
        # Similarity was measured against the *old* baseline — meaningless in the new one.
        for c in latest.cases:
            c.similarity = None
        store.write_snapshot(store.baseline_path(name), latest)
        table.add_row(name, "[green]baseline updated[/green]")

    console.print(table)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()
