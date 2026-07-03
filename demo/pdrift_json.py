"""JSON demo target: deterministic structured output (no real LLM).

Acceptance scenario (gate d): switch OUTPUTS to VARIANT — it removes one key
(user.email) and changes one nested value (user.address.city).
"""

import json

from pdrift import case

BIO = (
    "Ada Lovelace wrote the first published computer algorithm and is widely "
    "regarded as the first programmer."
)

BASE = {
    "profile": {
        "user": {
            "name": "Ada Lovelace",
            "email": "ada@example.com",
            "address": {"city": "Berlin", "zip": "10115"},
        },
        "plan": "pro",
        "bio": BIO,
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
        "bio": BIO,
    },
}

OUTPUTS = BASE  # switch to VARIANT for the acceptance scenario


@case(inputs="json.jsonl")
def jsonapi(input: str) -> str:
    return json.dumps(OUTPUTS[input], sort_keys=True)
