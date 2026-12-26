"""R8743. Actual queries against two conflicting delivery hypotheses."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "afdc9f455caf37b4004071c9309f9fc0162c0f1f"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("off", "copyA", "copyB", "explicitA", "explicitB", "damaged", "restored")


def file(n, label):
    if n not in range(8743, 8750) or NAMES[n - 8743] != label:
        raise ValueError("Invalid source carry study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaybranch-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8743]), PINS[n])


def report():
    from rtm_repair_memodaybranch_service import SEED, inputs

    return {
        "run": 8743,
        "registration": REG,
        "sources": [],
        "seed": SEED,
        "layout": "Two receipts and optional fresh SQLite discriminating intervention. No true source or future delivery outcome.",
    }, inputs()


if __name__ == "__main__":
    io.save(file(8743, "data"), *report())
