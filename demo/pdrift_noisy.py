"""Noisy demo target: simulates temperature noise.

Each call returns one of three pre-written paraphrases of the same answer,
chosen randomly (random.choice, no seed) — no real LLM involved.
"""

import random

from pdrift import case

PARAPHRASES = {
    "capital-france": [
        "The capital of France is Paris.",
        "Paris is the capital city of France.",
        "France's capital city is Paris.",
    ],
    "sky-color": [
        "The sky appears blue due to Rayleigh scattering of sunlight.",
        "Rayleigh scattering of sunlight makes the sky look blue.",
        "The sky looks blue because sunlight undergoes Rayleigh scattering.",
    ],
    "water-boil": [
        "Water boils at 100 degrees Celsius at sea level.",
        "At sea level, water boils at 100 degrees Celsius.",
        "The boiling point of water at sea level is 100 degrees Celsius.",
    ],
}

# Acceptance scenario (gate c): set True to genuinely change the meaning of
# the "water-boil" case while the other two stay noisy-but-equivalent.
MEANING_FLIP = False
FLIPPED = "Water never boils no matter how hot it gets; boiling is impossible."


@case(inputs="noisy.jsonl")
def noisy(input: str) -> str:
    if MEANING_FLIP and input == "water-boil":
        return FLIPPED
    return random.choice(PARAPHRASES[input])
