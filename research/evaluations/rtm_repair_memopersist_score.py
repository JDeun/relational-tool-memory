"""R7934. Score the confirmation panel with the preregistered R7922 tests."""

import rtm_repair_memoparallel_policy as base
from rtm_repair_memoparallel_score import evaluate

LOCK = "1b16e4943f674c2cabd2a40d8ffe8a42aa42078eb10c4496daca87876b09fc71"
COMMIT = "9c0d145645501670c25fca40b35b6e0e138e4c8f"


def report():
    import rtm_repair_memopersist_data as src

    if src.PINS[7933] != LOCK:
        raise ValueError("Changed confirmation predictions")
    raw = [
        src.io.load(src.file(n, m), src.PINS[n]) for n, m in enumerate(src.MODELS, 7931)
    ]
    return {
        "run": 7934,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in (7930, 7931, 7932, 7933)],
        "freeze": LOCK,
        "commit": COMMIT,
        "rates": base.RATES.tolist(),
        "methods": (*base.METHODS, "internal neutral"),
        "layout": "Confirmation model, family, true error pair and readout. Gain compares neutral and static. The seven direct comparisons have a separate Holm correction.",
    }, evaluate(src.io.load(src.file(7933, "policy"), LOCK), raw)


if __name__ == "__main__":
    import rtm_repair_memopersist_data as src

    src.io.save(src.file(7934, "score"), *report())
