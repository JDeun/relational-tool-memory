"""R7503. Unseen source questions, names, operators and arguments."""

import re

import numpy as np
import rtm_repair_memopos_data as old
from rtm_repair_memopos_feature import encode

REG = "3cff2e9e2a4e078d007e4d0799580135d60b4985"
io, PINS, MODELS, ROWS = old.io, old.PINS, old.MODELS, old.ROWS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memobranch-{label}.json"


DEST = file(7503, "data")


def sources():
    from rtm_repair_memobranch_phrases import ALIASES, TEMPLATES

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
    from rtm_repair_memobranch_order import entries as order
    from rtm_repair_memobranch_other import entries as other

    api = old.prior.prior.prior.prior
    history = [
        io.load(m.DEST, PINS[n])
        for n, m in [
            (7435, api),
            (7447, old.prior.prior.prior),
            (7475, old.prior),
            (7488, old),
        ]
    ]
    d = api.panel(order() + other(), history[0]["general"])
    old.unique(d, history)
    d.update(sources(), display=ROWS, train=history[0]["runs"])
    if set(d["aliases"].flat) & set(history[2]["aliases"].flat):
        raise ValueError("Reused names")
    d["oldPhi"], d["testPhi"] = encode(d["runs"])
    d["trainPhi"] = encode(d["train"])[1]
    np.testing.assert_array_equal(d["trainPhi"], history[-1]["trainPhi"])
    return {
        "run": 7503,
        "registration": REG,
        "sources": [PINS[n] for n in (7435, 7447, 7475, 7488)],
        "layout": "R7435 development training. Unseen operations, instructions and names. Sixteen styles each assigned to one order and one control pair.",
    }, d


if __name__ == "__main__":
    io.save(DEST, *report())
