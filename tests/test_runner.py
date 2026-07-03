import pytest

from pdrift import case
from pdrift.decorator import get_registry
from pdrift.runner import _load_cases, run_suite, source_hash


def _write_jsonl(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_cases_missing_id_uses_line_number(tmp_path):
    p = tmp_path / "c.jsonl"
    _write_jsonl(p, ['{"input": "a"}', '{"id": "x", "input": "b"}'])
    cases = _load_cases(p)
    assert cases[0]["id"] == "1"
    assert cases[1]["id"] == "x"


def test_load_cases_requires_input_key(tmp_path):
    p = tmp_path / "c.jsonl"
    _write_jsonl(p, ['{"nope": 1}'])
    with pytest.raises(ValueError):
        _load_cases(p)


def test_load_cases_skips_blank_lines_and_counts_lines(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('\n{"input": "a"}\n\n{"input": "b"}\n', encoding="utf-8")
    cases = _load_cases(p)
    # Blank lines are skipped but still count toward line numbers used as ids.
    assert [c["id"] for c in cases] == ["2", "4"]


def test_run_suite_ok(tmp_path):
    p = tmp_path / "c.jsonl"
    _write_jsonl(p, ['{"id": "1", "input": "hi"}'])

    @case(inputs=str(p))
    def upper(input):
        return input.upper()

    snap = run_suite(get_registry()["upper"])
    assert snap.suite == "upper"
    assert len(snap.cases) == 1
    assert snap.cases[0].output == "HI"
    assert snap.cases[0].status == "ok"
    assert snap.cases[0].latency_ms >= 0
    assert len(snap.function_source_hash) == 64


def test_run_suite_target_error_does_not_crash(tmp_path):
    p = tmp_path / "c.jsonl"
    _write_jsonl(p, ['{"id": "1", "input": "boom"}', '{"id": "2", "input": "ok"}'])

    @case(inputs=str(p))
    def flaky(input):
        if input == "boom":
            raise RuntimeError("kaboom")
        return input

    snap = run_suite(get_registry()["flaky"])
    assert snap.cases[0].status == "error"
    assert "kaboom" in snap.cases[0].output
    assert snap.cases[1].status == "ok"


def test_run_suite_non_str_output_is_error(tmp_path):
    p = tmp_path / "c.jsonl"
    _write_jsonl(p, ['{"id": "1", "input": "x"}'])

    @case(inputs=str(p))
    def bad(input):
        return 123

    snap = run_suite(get_registry()["bad"])
    assert snap.cases[0].status == "error"
    assert "must be str" in snap.cases[0].output


def test_source_hash_changes_with_source():
    def a(input):
        return input.upper()

    def b(input):
        return input.lower()

    assert source_hash(a) != source_hash(b)
