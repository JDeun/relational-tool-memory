"""R5804. Query only the selected time, once, after freezing all inspection policies."""

import re

import numpy as np
import rtm_regex_adaptive as task
from rtm_regex_alert_intervene import NAMES, route

REG = "19e51807f97fd9fce4faeb8ae9ad832b6e328e68"
LOCKS = (
    "526af1867d5b586d0077f2efe4c3761acabd2bf4a4c9516db670982ed359c492",
    "25d8e79a3faaaa098e90e6e81f373554f4282e8b27f9272dc787af3064823edc",
)
DEST = task.DEST.with_name("rtm-autoresearch-5804-regex-adaptive.json")


def questions(row):
    return (
        (r"\Ariver\.v[0-9]+\Z", f"RiVeR.V{row}"),
        (r"^map:[0-9]+$", f"start\nmap:{row}\nend"),
    )


def run_checks(n):
    tests = np.array([questions(i) for i in range(n)])
    answers = np.empty((n, 3, 2), np.uint8)
    for i, c, j in np.ndindex(answers.shape):
        pattern, text = tests[i, j].tolist()
        flags = (re.IGNORECASE | re.MULTILINE) if task.PAIRS[c, j] else 0
        answers[i, c, j] = re.search(pattern, text, flags) is not None
    if not (answers == task.PAIRS).all():
        raise ValueError("Unexpected reply")
    return tests, answers


def report():
    actions = []
    for name, digest in zip(NAMES, LOCKS, strict=True):
        path = DEST.with_name(f"rtm-autoresearch-5803-regex-adaptive-{name}.json")
        archive = task.load(path, digest)
        np.testing.assert_array_equal(
            archive["actions"], task.choose(archive["belief"])
        )
        actions.append(archive["actions"])
    actions = np.stack(actions)
    for k in task.DIRECT:
        np.testing.assert_array_equal(actions[0, :, k], actions[1, :, k])
    tests, answers = run_checks(task.N)
    selected = route(actions, answers)
    np.testing.assert_array_equal((selected != -1).sum(-1), 3 * (actions != 0))
    return (
        {
            "run": 5804,
            "registration": task.REG,
            "lock": REG,
            "sources": LOCKS,
            "names": NAMES,
            "calls": answers.size,
            "fee": task.FEE,
            "arms": task.ARMS,
            "axes": "answers=history,cause,query; selected=model,sample,arm,history,cause; -1 means skip, otherwise the one observed bit",
        },
        {"tests": tests, "answers": answers, "selected": selected, "actions": actions},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    task.save(DEST, *report())
