"""pdrift command-line interface."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from pdrift import store
from pdrift.runner import run_all
from pdrift.store import Snapshot, read_snapshot

app = typer.Typer(
    add_completion=False,
    help="Snapshot/regression testing for LLM prompts.",
)
console = Console()


# --- comparison ------------------------------------------------------------

# Per-case comparison verdicts.
IDENTICAL = "identical"
CHANGED = "changed"
NEW = "new case"
MISSING = "missing case"
ERROR = "error"


def _compare(baseline: Snapshot | None, current: Snapshot) -> list[tuple[str, str]]:
    """Return (case_id, verdict) rows comparing a fresh run to its baseline."""
    rows: list[tuple[str, str]] = []
    base_by_id = {c.id: c for c in baseline.cases} if baseline else {}
    cur_by_id = {c.id: c for c in current.cases}

    for cid, cur in cur_by_id.items():
        if cur.status == "error":
            rows.append((cid, ERROR))
        elif baseline is None or cid not in base_by_id:
            rows.append((cid, NEW))
        elif cur.output == base_by_id[cid].output:
            rows.append((cid, IDENTICAL))
        else:
            rows.append((cid, CHANGED))

    for cid in base_by_id:
        if cid not in cur_by_id:
            rows.append((cid, MISSING))

    rows.sort(key=lambda r: r[0])
    return rows


_STYLE = {
    IDENTICAL: "green",
    CHANGED: "yellow",
    NEW: "cyan",
    MISSING: "red",
    ERROR: "red",
}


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
) -> None:
    """Run all suites and compare to baseline (exact string match)."""
    snapshots = run_all(path)
    if not snapshots:
        console.print("[yellow]No suites found.[/yellow]")
        raise typer.Exit(code=0)

    table = Table(title="pdrift check")
    table.add_column("suite")
    table.add_column("case")
    table.add_column("result")

    any_diff = False
    for name, snap in snapshots.items():
        # Persist this run so `accept` can promote it.
        store.write_snapshot(store.latest_path(name), snap)

        bpath = store.baseline_path(name)
        baseline = read_snapshot(bpath) if bpath.exists() else None

        rows = _compare(baseline, snap)
        for cid, verdict in rows:
            if verdict != IDENTICAL:
                any_diff = True
            style = _STYLE.get(verdict, "")
            table.add_row(name, cid, f"[{style}]{verdict}[/{style}]" if style else verdict)

    console.print(table)

    if any_diff:
        console.print("[bold red]Drift detected.[/bold red]")
        raise typer.Exit(code=1)
    console.print("[bold green]All identical.[/bold green]")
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
        store.write_snapshot(store.baseline_path(name), latest)
        table.add_row(name, "[green]baseline updated[/green]")

    console.print(table)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()
