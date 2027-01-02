"""R7521. Unseen source questions, names, operators and arguments."""

import re

import numpy as np
import rtm_repair_memobranch_data as previous
import rtm_repair_memopos_data as old
from rtm_repair_memopos_feature import encode

REG = "08c488d0b1b21a7731e2893dca0fc3c2bf8fcc3a"
io, PINS, MODELS, ROWS = old.io, old.PINS, old.MODELS, old.ROWS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofrozen-{label}.json"


DEST = file(7521, "data")


def sources():
    from rtm_repair_memofrozen_phrases import ALIASES, TEMPLATES

    aliases = np.asarray(ALIASES)
    if (
        aliases.shape != (32, 2)
        or len(set(aliases.flat)) != 64
        or any(not re.fullmatch("[A-Za-z]{4}", x) for x in aliases.flat)
    ):
        raise ValueError("Invalid names")
    style = np.tile(np.arange(16), 2)
    fmt = ((style % 4) + np.repeat([0, 1], 16)) % 4
    order = ((style // 4) + np.repeat([0, 1], 16)) % 2
    instructions = []
    headers = []
    for i, (a, b) in enumerate(aliases):
        names = (a, b)
        for lang in (0, 1):
            form = TEMPLATES[style[i]][lang]
            if form.count("{use}") != 1 or form.count("{drop}") != 1:
                raise ValueError("Invalid instruction")
            for k in (0, 1):
                instructions.append(form.format(use=names[k], drop=names[1 - k]))
                role = (("function", "printed slip"), ("함수", "전표"))[lang]
                lines = []
                for j in (0, 1):
                    name = '"' + names[k ^ j] + '"'
                    noun = role[j]
                    lines.append(
                        (
                            f"{name} = {noun}",
                            f"{noun} [{name}]",
                            f"{name} ({noun})",
                            f"{noun} → {name}",
                        )[fmt[i]]
                    )
                headers.append(tuple(lines[:: 1 - 2 * order[i]]))
    return {
        "aliases": aliases,
        "styles": style,
        "format": fmt,
        "order": order,
        "instructions": np.array(instructions).reshape(32, 2, 2),
        "headers": np.asarray(headers).reshape(32, 2, 2, 2),
    }


def report():
    from rtm_repair_memofrozen_order import entries as order
    from rtm_repair_memofrozen_other import entries as other

    api = old.prior.prior.prior.prior
    history = [
        io.load(m.DEST, PINS[n])
        for n, m in [
            (7435, api),
            (7447, old.prior.prior.prior),
            (7475, old.prior),
            (7488, old),
            (7503, previous),
        ]
    ]
    d = api.panel(order() + other(), history[0]["general"])
    old.unique(d, history)
    d.update(sources(), display=ROWS)
    if set(d["aliases"].flat) & (
        set(history[2]["aliases"].flat) | set(history[4]["aliases"].flat)
    ):
        raise ValueError("Reused names")
    d["oldPhi"], d["testPhi"] = encode(d["runs"])
    calibrated = io.load(
        io.ROOT / "rtm-autoresearch-7518-prefix-repair-memoabstain-policy.json",
        PINS[7518],
    )
    d["slope"] = calibrated["slope"]
    for n, name in enumerate(MODELS, 7504):
        check = io.load(previous.file(n, name), PINS[n])
        for key in ("parameters", "trainError"):
            d[name + "_" + key] = check[key]
        for mode in ("internal", "single", "external", "direct"):
            for key in ("direction", "condition_weight", "metric_weight"):
                d[name + "_" + mode + "_" + key] = check[mode + "_" + key]
    return {
        "run": 7521,
        "registration": REG,
        "sources": [PINS[n] for n in (7435, 7447, 7475, 7488, 7503, 7504, 7505, 7518)],
        "layout": "Unseen operations, instructions and names. R7504–05 cached training errors and weights, R7518 confidence slopes. No calibration examples or earlier predictions supplied.",
    }, d


if __name__ == "__main__":
    io.save(DEST, *report())
