"""R7611. Unseen source questions, names, operators and arguments."""

import re

import numpy as np
import rtm_repair_memobranch_data as previous
import rtm_repair_memocenter_data as center
import rtm_repair_memofeedback_data as feedback
import rtm_repair_memofit_data as fit
import rtm_repair_memofrozen_data as frozen
import rtm_repair_memopos_data as old
import rtm_repair_memoselect_data as selected
import rtm_repair_memosigned_data as signed
from rtm_repair_memopos_feature import encode

REG = "f0f34b68f54445c85e5920d2fdc973a291cf2262"
io, PINS, MODELS, ROWS = old.io, old.PINS, old.MODELS, old.ROWS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoprobe-{label}.json"


DEST = file(7611, "data")


def sources():
    from rtm_repair_memoprobe_phrases import ALIASES, TEMPLATES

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


def factories():
    from rtm_repair_memoprobe_order import factory as order
    from rtm_repair_memoprobe_other import factory as other

    return order() + other()


def materialize():
    return [
        (
            *names,
            *(
                (repr(args), *(repr(f(*args)) for f in functions))
                for args in (past, probe, query)
            ),
        )
        for names, functions, past, probe, query in factories()
    ]


def independent(d, history):
    names = set(d["operators"].flat)
    runs = d["runs"]
    args = set(runs[:, :, 0].flat)
    if len(names) != 64 or len(args) != 48:
        raise ValueError("Nonunique tasks")
    for before in history:
        if names.intersection(before["operators"].flat) or args.intersection(
            before["runs"][:, :, 0].flat
        ):
            raise ValueError("Reused data")
    for group in runs.reshape(8, 4, 3, 3):
        if not (group[:, :2, 0] == group[:1, :2, 0]).all():
            raise ValueError("Changed shared input")
        x = group[:, :2, 1:].transpose(1, 0, 2).reshape(2, 8)
        if len(set(zip(*x))) != 8 or any(len(set(row)) == 8 for row in x):
            raise ValueError("Bad collisions")
        if set(x.flat) & set(group[:, 2, 1:].flat):
            raise ValueError("Repeated output")


def report():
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
            (7566, selected),
            (7581, signed),
            (7596, fit),
        ]
    ]
    d = api.panel(materialize(), history[0]["general"])
    independent(d, history)
    d.update(sources(), display=ROWS)
    if any(
        "aliases" in ref and set(d["aliases"].flat).intersection(ref["aliases"].flat)
        for ref in history
    ):
        raise ValueError("Reused names")
    d["oldPhi"], d["testPhi"] = encode(d["runs"])
    d["slope"] = history[6]["slope"]
    for n, name in enumerate(MODELS, 7537):
        prior = io.load(feedback.file(n, name), PINS[n])
        for key in ("direction", "condition_weight", "metric_weight", "gate_weight"):
            for mode in ("feedback", "vector", "external", "direct"):
                k = mode + "_" + key
                d[name + "_" + k] = prior[k]
    for n, name in enumerate(MODELS, 7567):
        prior = io.load(selected.file(n, name), PINS[n])
        for key in ("score_0_weight", "score_0_bias", "score_2_weight"):
            for mode in ("feedback", "vector", "external", "direct"):
                k = mode + "_" + key
                d[name + "_" + k] = prior[k]
    if len(d["general"]) != 24:
        raise ValueError("Unexpected general panel")
    # One function request per operation, with both answer presentations.
    i, l, m, k, s, _ = ROWS.T
    mask = (l == i % 2) & (m == k) & (m == (i // 2) % 2) & (s == (i // 4) % 2)
    d["liveRows"] = np.flatnonzero(mask)
    d["liveWorld"] = (i[mask] // 8) % 2
    np.testing.assert_array_equal(i[mask], np.repeat(np.arange(32), 2))
    return {
        "run": 7611,
        "registration": REG,
        "sources": [
            PINS[n]
            for n in (
                7435,
                7447,
                7475,
                7488,
                7503,
                7521,
                7536,
                7537,
                7538,
                7551,
                7566,
                7567,
                7568,
                7581,
                7596,
            )
        ],
        "layout": "Eleven prior panels excluded. Frozen R7537/38 readers and R7567/68 selectors. Live check rows and rules depend only on operation index.",
    }, d


if __name__ == "__main__":
    io.save(DEST, *report())
