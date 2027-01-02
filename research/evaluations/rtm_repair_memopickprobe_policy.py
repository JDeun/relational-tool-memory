"""R7846. Translate a sealed pre-observation plan to one probe per task."""

import json
from ast import literal_eval
from fractions import Fraction

import numpy as np
import rtm_repair_memopick_choice as pre
import rtm_repair_memopick_data as src

io, PINS = src.io, src.PINS
REG = "4c2915492e920b881b5f40261d8fe37862439684"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopickprobe-{label}.json"


DEST = file(7846, "policy")
NAMES = ("hypotheses", "random", "reverse", "U", "V", "farther")


def one(row):
    history, inputs, question = (
        tuple(row[k]) for k in ("observed", "probes", "question")
    )
    v = pre.decide(history, inputs, question)
    a = v["choice"]
    if v["value"] != row["value"] or v["votes"] != row["votes"] or a != row["choice"]:
        raise ValueError("Changed plan")
    if (
        pre.decide(history, inputs[::-1], question)["choice"] != -a
        or pre.decide(history, inputs, (question[0], question[2], question[1]))[
            "choice"
        ]
        != a
    ):
        raise ValueError("Order cue")

    def distance(t):
        return sum(
            abs(x - y)
            for x, y in zip(literal_eval(history[0]), literal_eval(t), strict=True)
        )

    far = np.sign(distance(inputs[0]) - distance(inputs[1]))
    return [a, 0, -a, 1, -1, far], [float(Fraction(x)) for x in row["value"]]


def policy(plan):
    data = [one(line) for tool in plan for line in tool]
    priority, value = map(np.asarray, zip(*data, strict=True))
    return {
        "priority": priority.reshape(64, 2, 6).astype(np.int8),
        "value": value.reshape(64, 2, 2),
    }


def report():
    if io.sha(pre.CHOICES) != src.BEFORE:
        raise ValueError("Reading unsealed plan")
    return {
        "run": 7846,
        "registration": REG,
        "sources": [PINS[7840]],
        "hash": src.BEFORE,
        "policies": NAMES,
        "layout": "Tool, observed history version, policy. +1 selects U, -1 V. No access to either check response.",
    }, policy(json.loads(pre.CHOICES.read_text()))


if __name__ == "__main__":
    io.save(DEST, *report())
