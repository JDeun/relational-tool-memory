"""R6127. Calibrate each new arm only on the original validation pairs."""

import json

import numpy as np
import rtm_repair_group_data as data
import rtm_repair_plan as prior

PINS = data.PINS
io = data.io
file = data.data.file
DEST = file(6127, "group-plan")
ARMS = (
    *prior.ARMS,
    "group",
    "groupEpisode",
    "groupRelation",
    "groupScalar",
    "groupRoll",
    "groupLogistic",
    "groupOutside",
)


def read(i):
    name = data.data.MODELS[i]
    path = file(6125 + i, "group-" + name)
    raw = io.load(path, PINS[6125 + i])
    info = json.loads(path.read_text())
    old = json.loads(file(6082 + i, "fit-" + name).read_text())
    if not (
        info["registration"] == data.REG
        and info["source"] == PINS[6124]
        and info["revision"] == old["revision"]
        and info["name"] == name
        and info["ordinary"] == [6, 0]
        and info["ratio"] <= 0.20001
        and info["offGap"] <= 1e-3
        and all(n > 0 and gap <= 1e-3 for n, gap in info["live"])
        and 0 <= info["internal"] - info["external"] < 13
    ):
        raise ValueError("Invalid training or capture metadata")
    np.testing.assert_array_equal(raw["states"][0], raw["states"][-1])
    np.testing.assert_array_equal(raw["logits"][0], raw["logits"][-1])
    np.testing.assert_allclose(
        raw["score"][:5], prior.balance(raw["logits"][:5]), atol=1e-12, rtol=0
    )
    slopes = prior.calibrate(
        raw["score"][:, :96], data.data.base.schedule()[8:12].ravel() < 2
    )[:, 0]
    current = prior.sigmoid(raw["score"][:, 48:] * slopes[:, None]).reshape(7, 36, 4)
    history = [
        io.load(file(n, tag), PINS[n])["prob"][i, :8]
        for n, tag in ((6084, "plan"), (6099, "source-plan"), (6113, "select-plan"))
    ]
    prob = np.concatenate([np.concatenate(history, 1), current])
    revision = prior.sigmoid(
        prior.balance(raw["logits"][[0, 6, 7], 48:]) * slopes[0]
    ).reshape(3, 36, 4)
    np.testing.assert_array_equal(revision[0], prob[8])
    return {
        "prob": prob,
        "slope": slopes,
        "revision": revision,
        "changed": (raw["states"][0, 48:] != raw["states"][1, 48:]).any((-2, -1)),
        "ordinary": np.stack(
            [
                raw["general_" + k]
                for k in ("count", "flipCount", "lostCount", "gainedCount")
            ]
        ),
    }


def report():
    values = [read(i) for i in range(2)]
    v = {k: np.stack([val[k] for val in values]) for k in values[0]}
    buy = abs(v["prob"] - 0.5).argmin(-1, keepdims=True) == np.arange(4)
    matched = np.broadcast_to(buy[:, 3:4], buy.shape)
    return {
        "run": 6127,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6084, 6099, 6113, 6124, 6125, 6126)],
        "arms": ARMS,
        "layout": "Model, reader, 36 held operation pairs, four cases. Slope for each of seven new readers fitted on 16 validation rows only.",
    }, {**v, "buy": buy, "fixed": matched}


if __name__ == "__main__":
    io.save(DEST, *report())
