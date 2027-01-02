"""R7566. Unseen source questions, names, operators and arguments."""

import re

import numpy as np
import rtm_repair_memobranch_data as previous
import rtm_repair_memocenter_data as center
import rtm_repair_memofeedback_data as feedback
import rtm_repair_memofrozen_data as frozen
import rtm_repair_memopos_data as old
from rtm_repair_memopos_feature import encode

REG = "e7ed7ada39ff99408548e66dd8e904a35c7655c8"
io, PINS, MODELS, ROWS = old.io, old.PINS, old.MODELS, old.ROWS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoselect-{label}.json"


DEST = file(7566, "data")


def sources():
    from rtm_repair_memoselect_phrases import ALIASES, TEMPLATES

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
    from rtm_repair_memoselect_order import entries as order
    from rtm_repair_memoselect_other import entries as other

    api = old.prior.prior.prior.prior
    history = [
        io.load(m.DEST, PINS[n])
        for n, m in [
            (7435, api),
            (7447, old.prior.prior.prior),
            (7475, old.prior),
            (7488, old),
            (7503, previous),
            (7521, frozen),
            (7536, feedback),
            (7551, center),
        ]
    ]
    d = api.panel(order() + other(), history[0]["general"])
    old.unique(d, history)
    d.update(sources(), display=ROWS)
    if set(d["aliases"].flat) & (
        set(history[2]["aliases"].flat)
        | set(history[4]["aliases"].flat)
        | set(history[5]["aliases"].flat)
        | set(history[6]["aliases"].flat)
        | set(history[7]["aliases"].flat)
    ):
        raise ValueError("Reused names")
    d["oldPhi"], d["testPhi"] = encode(d["runs"])
    d["train"] = history[0]["runs"]
    d["trainPhi"] = encode(d["train"])[1]
    np.testing.assert_array_equal(d["trainPhi"], history[4]["trainPhi"])
    d["slope"] = history[6]["slope"]
    for n, name in enumerate(MODELS, 7537):
        prior = io.load(feedback.file(n, name), PINS[n])
        for key in ("direction", "condition_weight", "metric_weight", "gate_weight"):
            for mode in ("feedback", "vector", "external", "direct"):
                k = mode + "_" + key
                d[name + "_" + k] = prior[k]
    # One function request per operation, with both answer presentations.
    i, l, m, k, s, _ = ROWS.T
    mask = (l == i % 2) & (m == k) & (m == (i // 2) % 2) & (s == (i // 4) % 2)
    d["liveRows"] = np.flatnonzero(mask)
    d["liveWorld"] = (i[mask] // 8) % 2
    np.testing.assert_array_equal(i[mask], np.repeat(np.arange(32), 2))
    return {
        "run": 7566,
        "registration": REG,
        "sources": [
            PINS[n]
            for n in (7435, 7447, 7475, 7488, 7503, 7521, 7536, 7537, 7538, 7551)
        ],
        "layout": "Eight previous panels excluded. R7435 training and four frozen R7537/38 weights. Live check rows and rules depend only on operation index.",
    }, d


if __name__ == "__main__":
    io.save(DEST, *report())
