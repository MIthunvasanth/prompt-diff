from pathlib import Path

from pdrift import case
from pdrift.decorator import get_registry


def test_registers_by_function_name(tmp_path):
    p = tmp_path / "cases.jsonl"
    p.write_text("{}", encoding="utf-8")

    @case(inputs=str(p))
    def my_suite(input):
        return input

    reg = get_registry()
    assert "my_suite" in reg
    assert reg["my_suite"].name == "my_suite"
    assert reg["my_suite"].func is my_suite


def test_does_not_run_at_import():
    calls = []

    @case(inputs="whatever.jsonl")
    def side_effect(input):
        calls.append(input)
        return input

    # Decoration alone must not invoke the function.
    assert calls == []


def test_relative_inputs_resolved_against_defining_file():
    @case(inputs="cases.jsonl")
    def s(input):
        return input

    resolved = get_registry()["s"].inputs_path
    assert resolved.is_absolute()
    assert resolved.parent == Path(__file__).resolve().parent
    assert resolved.name == "cases.jsonl"
