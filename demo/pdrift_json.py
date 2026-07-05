"""JSON demo target: deterministic structured output (no real LLM).

Acceptance scenarios - switch OUTPUTS to:
- REORDERED: same values, topics array shuffled (must NOT flag, issue #6)
- REPHRASED: only the long bio reworded (must bucket TRIVIAL, issue #2)
- VARIANT:   email removed + city changed (structural, must flag MEANINGFUL)
"""

import json

from pdrift import case

BIO = (
    "Ada Lovelace wrote the first published computer algorithm and is widely "
    "regarded as the first programmer."
)

BIO_REPHRASED = (
    "Ada Lovelace authored the first published computer algorithm and is widely "
    "considered the first programmer."
)

BASE = {
    "profile": {
        "user": {
            "name": "Ada Lovelace",
            "email": "ada@example.com",
            "address": {"city": "Berlin", "zip": "10115"},
        },
        "plan": "pro",
        "topics": ["pricing", "onboarding", "support"],
        "bio": BIO,
    },
}

REORDERED = {
    "profile": {
        **BASE["profile"],
        "topics": ["support", "pricing", "onboarding"],  # same set, new order
    },
}

REPHRASED = {
    "profile": {
        **BASE["profile"],
        "bio": BIO_REPHRASED,  # only change: reworded long string
    },
}

VARIANT = {
    "profile": {
        "user": {
            "name": "Ada Lovelace",
            # email removed
            "address": {"city": "Munich", "zip": "10115"},
        },
        "plan": "pro",
        "topics": ["support", "pricing", "onboarding"],  # reorder must NOT add noise
        "bio": BIO,
    },
}

OUTPUTS = BASE  # switch per acceptance scenario


@case(inputs="json.jsonl")
def jsonapi(input: str) -> str:
    return json.dumps(OUTPUTS[input], sort_keys=True)
