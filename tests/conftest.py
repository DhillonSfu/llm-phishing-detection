"""Small invented datasets. No real email text is used in the tests."""

import numpy as np
import pandas as pd
import pytest

from phishstudy.data import FEATURES, GENERATORS

LEGIT = ["agenda", "minutes", "lunch", "schedule", "library", "garden", "report", "travel"]
PHISHING = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
HUMAN = ["hey", "thx", "cheers", "gonna", "btw", "yeah", "ok", "sorry"]
MACHINE = ["furthermore", "additionally", "regarding", "sincerely", "ensure", "kindly", "hence"]


@pytest.fixture
def emails() -> pd.DataFrame:
    """Forty distinct texts for each author and intent."""
    rng = np.random.default_rng(0)
    rows = []
    for author, style in (("human", HUMAN), ("machine", MACHINE)):
        for phishing, topic in ((0, LEGIT), (1, PHISHING)):
            for number in range(40):
                words = [*rng.choice(style, 6), *rng.choice(topic, 4), f"id{author}{number}"]
                rows.append((" ".join(words), author, phishing))
    return pd.DataFrame(rows, columns=["text", "author", "phishing"])


@pytest.fixture
def features() -> pd.DataFrame:
    """Random style features where machine emails score higher than human ones."""
    rng = np.random.default_rng(0)
    parts = []
    for source, shift in {"corpus": 0.0, **dict.fromkeys(GENERATORS, 1.5)}.items():
        part = pd.DataFrame(rng.normal(shift, 1, (80, len(FEATURES))), columns=FEATURES)
        part["source"], part["machine"] = source, int(source != "corpus")
        part["category"] = np.tile(["one", "two"], 40)
        part["text"] = [f"{source} text {number}" for number in range(80)]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)
