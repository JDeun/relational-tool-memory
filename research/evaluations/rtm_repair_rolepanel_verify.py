"""R7017. Audit held-out operation traces, frozen readouts and causal replay."""

import json

import numpy as np
import rtm_repair_rolepanel_data as src
import rtm_repair_rolepanel_tools as tools
import rtm_repair_roletrust_verify as audit
from rtm_repair_rolepanel_en import EN
from rtm_repair_rolepanel_ko import KO

io, PINS = src.io, src.PINS
glass = audit.glass
DEST = src.file(7017, "verify")


def unchanged(data, dev, trained, policy):
    for left, right in (
        (data["coef"], trained["coef"]),
        (data["weights"], dev["weights"]),
        (policy["coef"], data["coef"]),
        (policy["grid"], trained["grid"]),
    ):
        if not np.array_equal(left, right):
            raise ValueError("Transfer parameters changed")
    audit.panel.disjoint(dev, data)


def report():
    data = io.load(src.DEST, PINS[7012])
    old = io.load(glass.src.DEST, PINS[6988])
    dev = io.load(src.dev.DEST, PINS[7000])
    trained = io.load(audit.src.DEST, PINS[7009])
    policy = io.load(src.file(7015, "policy"), PINS[7015])
    score = io.load(src.file(7016, "score"), PINS[7016])
    count = io.load(glass.archive.law.DEST, PINS[6926])["count"]
    unchanged(data, dev, trained, policy)
    audit.panel.disjoint(old, data)
    training, captures = [], []
    for j, name in enumerate(src.MODELS):
        path = src.file(7013 + j, name)
        raw = io.load(path, PINS[7013 + j])
        meta = json.loads(path.read_text())
        if (
            meta["physicalMode"] != "shared"
            or meta["name"] != name
            or meta["read"] - meta["block"] != 2
        ):
            raise ValueError("Wrong live replay")
        unit = io.load(glass.status.file(6899 + j, name), PINS[6899 + j])["unit"]
        glass.geometry(raw, unit, glass.status.SCALE[j])
        captures.append(raw)
        training.append(io.load(glass.src.file(6989 + j, name), PINS[6989 + j]))
    out = audit.verify(
        old, training, data, count, captures, policy, score, EN=EN, KO=KO, tools=tools
    )
    return {
        "run": 7017,
        "registration": src.REG,
        "sources": [
            PINS[i]
            for i in (
                6899,
                6900,
                6926,
                6988,
                6989,
                6990,
                7000,
                7009,
                7012,
                7013,
                7014,
                7015,
                7016,
            )
        ],
        "layout": "R7011 audit on R7012 with additional cross-panel checks of frozen slopes, disjoint observations, geometry and physical replay mode.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
