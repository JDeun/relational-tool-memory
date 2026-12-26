"""R7063. Use a visible example or a generic diagnostic for the same conflict call."""

import csv

import numpy as np
import rtm_repair_casetransfer_data as prev
from rtm_repair_casewrite_tools import _run
from rtm_repair_exampleprobe_parse import parse

io, PINS = prev.io, prev.PINS
REG = "de8177edfa6c853270bceb27b8064d60ef3e75fb"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-exampleprobe-{label}.json"


DEST = file(7063, "policy")


def operands(prompts):
    rows = []
    for a, b in prompts:
        x = parse(a)
        if x != parse(b):
            raise ValueError("Example depends on displayed order")
        rows.append(("", "") if x is None else x)
    return np.array(rows)


def first_position(group, orientation, x):
    # Environment only. The decision receives just the returned string.
    return _run(group, orientation, x)


def outcomes(group, parsed, diagnostics):
    active = (parsed != "").all(-1)
    replies = []
    failed = []
    for m in range(2):
        row = []
        mask = []
        for i, g in enumerate(group):
            x = parsed[i, 0] if active[i] else diagnostics[g, 2]
            try:
                reply = first_position(g, m, x)
                error = False
            except (ValueError, TypeError, ArithmeticError, csv.Error):
                # The intervention has already spent the call. No second call.
                reply = ""
                error = True
            row.append(reply)
            mask.append(error)
        replies.append(row)
        failed.append(mask)
    return active, np.array(replies), np.array(failed)


def decide(choice, signal, active, observed, failed, expected):
    normal = signal[:, None, None, :] * choice[None]
    match = np.where(failed, 0, np.where(observed == expected[None], 1, -1))
    adaptive = np.where(active, match[:, None, None, :], normal)
    return np.stack([normal, adaptive])


def report():
    panel = io.load(prev.DEST, PINS[7057])
    old = io.load(prev.prev.DEST, PINS[7051])
    fixed = io.load(prev.file(7060, "policy"), PINS[7060])
    parsed = operands(panel["prompt"])
    description = (operands(old["prompt"]) != "").all(-1)
    groups = panel["index"][:, 0]
    active, observed, failed = outcomes(groups, parsed, panel["inputs"])
    signal = panel["signal"][groups, :, 2].T
    action = decide(
        fixed["choice"][:, 0], signal, active, observed, failed, parsed[:, 1]
    )
    return {
        "run": 7063,
        "registration": REG,
        "sources": [PINS[n] for n in (7051, 7057, 7060)],
        "layout": "Parsed request input/output or empty pair. Description flags the R7051 panel. Observed response and failed execution by effective orientation then ticket. Action by generic or example, effective orientation, model, reader, ticket. Positive selects the first endpoint, zero is a tie. No attempt to identify a canonical operation from the example.",
    }, {
        "active": active,
        "parsed": parsed,
        "observed": observed,
        "failed": failed,
        "description": description,
        "action": action,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
