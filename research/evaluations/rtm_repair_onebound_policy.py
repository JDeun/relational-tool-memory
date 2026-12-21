"""R7249. Post-hoc transfer of single, matched direct controls across three panels."""

import numpy as np
import rtm_repair_pairedops_policy as previous
import rtm_repair_repeatstop_policy as second
import rtm_repair_routelimit_policy as limit
import rtm_repair_stopaudit_policy as first
import rtm_repair_valuegrid_policy as third

io, PINS, gain = previous.io, previous.PINS, previous.gain
REG = "8caed29b11463894145aa3050c766ff6f4737836"
SOURCES = (7160, 7186, 7187, 7188, 7189, 7195, 7201, 7204, 7210, 7213, 7225, 7231)
PAIRS = ((1, 1), (2, 2))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-onebound-{label}.json"


DEST = file(7249, "policy")


def inputs():
    mass = io.load(first.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    for (n, src), stop in zip(previous.PANELS, (first, second, third), strict=True):
        d = io.load(src.DEST, PINS[n])
        if n == 7225:
            f = io.load(stop.DEST, PINS[7231])
            yield d["index"], f["bank"], f["grid"], f["stopState"][..., 1, :], mass
            continue
        bank = io.load(src.file(n + 3, "policy"), PINS[n + 3])["bank"]
        state = io.load(stop.DEST, PINS[n + 9])["state"][..., 1, :]
        if n == 7201:
            grid = io.load(gain.DEST, PINS[7213])["grid"]
        else:
            labels, relation = gain.relation(d)
            rows = []
            for i, name in enumerate(src.MODELS, 7187):
                raw = io.load(src.file(i, name), PINS[i])
                rows.append(
                    gain.observe(
                        raw["hidden"],
                        raw["logits"][0],
                        d["order"],
                        d["historyIndex"][:, 3],
                        labels,
                        relation,
                    )
                )
            grid = np.stack(rows)
        yield d["index"], bank, grid, state, mass


def contrast(route, bank, grid, state, mass):
    f = limit.freeze(route, bank, grid, state, mass)
    action = f["action"]
    diff = np.stack(
        [
            action[m, ..., 0] - action[m, ..., 1 + gain.PAIRS.index(pair)]
            for m, pair in enumerate(PAIRS)
        ]
    )
    if np.any(diff[..., 0]):
        raise ValueError("Different bypass")
    return diff, f["weight"]


def report():
    diff, w = zip(
        *(contrast(idx[:, :2], *args) for idx, *args in inputs()), strict=True
    )
    return {
        "run": 7249,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "gains": PAIRS,
        "layout": "Post-hoc matched votes, internal minus direct, by panel, model, state, question and action. The panel weights sum to one each.",
    }, {"diff": np.stack(diff), "weight": np.stack(w)}


if __name__ == "__main__":
    io.save(DEST, *report())
