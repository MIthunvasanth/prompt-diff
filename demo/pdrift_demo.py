"""Demo suite: a deterministic fake target (no real LLM)."""

from pdrift import case


@case(inputs="demo.jsonl")
def demo(input: str) -> str:
    # Slice 1 fake "prompt": deterministic, offline, exact-match testable.
    return input.lower()
