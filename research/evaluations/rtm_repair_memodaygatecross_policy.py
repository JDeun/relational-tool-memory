"""R9242. Transfer fixed source decisions to an unseen set of policies."""

import rtm_regex_alert as io
import rtm_repair_memodayonly_data as only
import rtm_repair_memodaysoftgate_data as soft
from rtm_prefix_locks import PINS

REG = "df579c2516d2d52535562a88d6c651839217d883"
NAMES = ("policy", "score", "verify")
ARMS = ("alone", "off", "concat", "post")


def file(n, label):
    if n not in range(9242, 9245) or label != NAMES[n - 9242]:
        raise ValueError("Unknown crossed policy stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaygatecross-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9242]), PINS[n])


def report():
    return {
        "run": 9242,
        "registration": REG,
        "sources": [PINS[n] for n in (9231, 9239)],
        "arms": ARMS,
        "modes": soft.MODES,
        "layout": "Clean scores by reader, institution, policy and pair. Source decisions and probabilities unchanged across panels.",
    }, {
        "base": only.read(9239)["scores"][0, [0, 1, 3, 4]].reshape(4, 2, 32, 8),
        "p": soft.read(9231)["p"],
    }


if __name__ == "__main__":
    io.save(file(9242, "policy"), *report())
