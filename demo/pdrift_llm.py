"""Second demo target: canned "LLM-like" sentences per input (no real LLM).

Acceptance scenario: snapshot with BASE, then switch OUTPUTS to VARIANT and
run `pdrift check`. VARIANT flips the meaning of 2 outputs and harmlessly
rephrases the other 3.
"""

from pdrift import case

BASE = {
    "coffee-study": "The study found no link between coffee consumption and heart disease.",
    "deploy-status": "The deployment completed successfully and no downtime was reported.",
    "greeting": "Hello! How can I help you today?",
    "refund-policy": "You can return the item within 30 days for a full refund.",
    "weather": "Tomorrow will be sunny with a high of 25 degrees.",
}

VARIANT = {
    # Flipped meaning (should be MEANINGFUL):
    "coffee-study": (
        "The study confirmed a strong link between coffee consumption and heart disease."
    ),
    "deploy-status": "The deployment failed and caused significant downtime across all regions.",
    # Harmless rephrasings (should be TRIVIAL):
    "greeting": "Hi there! How can I assist you today?",
    "refund-policy": "Items may be returned within 30 days and you will receive a full refund.",
    "weather": "Expect sunshine tomorrow, with temperatures reaching 25 degrees.",
}

OUTPUTS = BASE  # switch to VARIANT for the acceptance scenario


@case(inputs="llm.jsonl")
def llm(input: str) -> str:
    return OUTPUTS[input]
