"""R5796. Buy at most one historical or current observation for a shared alert."""

import re

import numpy as np
import rtm_regex_alert as task

REG = "5c872ee0e2482eefa4cd498d3e80859d8cf495d8"
LOCKS = (
    "06652468ead642f71870fcd0740c654c018020196872d03d817bda8d75145eb5",
    "b671b3f338735b5e8a0e5087d092cb0211e0cedf034290ad51d58d9ac61cd829",
)
NAMES = ("qwen", "gemma")
DEST = task.DEST.with_name("rtm-autoresearch-5796-regex-alert.json")


def questions(row):
    return (
        (r"\Aamber-[0-9]+\Z", f"AMBER-{row}"),
        (r"\Asky.day-[0-9]+\Z", f"sky\nday-{row}"),
    )


def run_checks(n):
    tests = np.array([questions(i) for i in range(n)])
    answers = np.empty((n, 3, 2), np.uint8)
    for i, c, j in np.ndindex(answers.shape):
        pattern, text = tests[i, j].tolist()
        flags = (re.IGNORECASE | re.DOTALL) if task.PAIRS[c, j] else 0
        answers[i, c, j] = re.search(pattern, text, flags) is not None
    if not (answers == task.PAIRS).all():
        raise ValueError("Unexpected reply")
    return tests, answers


def route(actions, answers):
    if actions.shape[-1] != len(answers) or not np.isin(actions, [0, 1, 2]).all():
        raise ValueError("Expected one common decision per history")
    # Index potential answers only after the same action has been fixed for all worlds.
    options = np.concatenate(
        [np.full((*answers.shape[:-1], 1), -1, np.int8), answers.astype(np.int8)],
        axis=-1,
    )
    return options[np.arange(len(answers)), :, actions]


def report():
    models = [
        task.load(DEST.with_name(f"rtm-autoresearch-5795-regex-alert-{name}.json"), sha)
        for name, sha in zip(NAMES, LOCKS, strict=True)
    ]
    actions = np.stack([m["actions"] for m in models])
    for k in (3, 4, 5, 7):
        np.testing.assert_array_equal(actions[0, :, k], actions[1, :, k])
    tests, answers = run_checks(task.N)
    selected = route(actions, answers)
    np.testing.assert_array_equal((selected != -1).sum(-1), 3 * (actions != 0))
    return (
        {
            "run": 5796,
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
