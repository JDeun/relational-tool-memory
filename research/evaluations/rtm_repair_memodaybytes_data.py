"""R8726. Replay the preregistered account stream with two payload limits."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "5a593b0f33c2b85a7561b315b38b2c6b666f7d6d"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("full", "packed", "points", "hidden", "text")
LIMITS = (256 * 1024, 4 * 1024 * 1024)
COLUMNS = (0, 0, 0, 2, 3)


def file(n, label):
    if n not in range(8726, 8733) or NAMES[n - 8726] != label:
        raise ValueError("Invalid byte trial")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaybytes-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8726]), PINS[n])


def report():
    import rtm_repair_memodaydefer_data as prior

    return {
        "run": 8726,
        "registration": REG,
        "sources": [PINS[8719]],
        "arms": ARMS,
        "limits": LIMITS,
        "layout": "Same request stream, change records by transaction. Full, 4-bit, two scores, hidden and text. Reverse capacity order on Gemma.",
    }, prior.read(8719)


if __name__ == "__main__":
    io.save(file(8726, "data"), *report())
