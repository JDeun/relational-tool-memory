"""R5890. Freeze the two-backbone test of the terminal-token readout."""

import json

import numpy as np
import rtm_prefix_locks as locks
import rtm_retrieval_data as data

center = data.center
blend = center.blend
primary = center.plan
io = data.io
SOURCE = "c609956b2f4dcfa92fccd97d5ff304d26469083d4b8365cb208b9f2d230cd49d"
OBS = "15f7d335f7ff9a7da5b590f0b7e01f77cbf4218e982234e347afe88d6a878493"
ARMS = ("internal", "direct", "swapped", "external", "neutral")
DEST = data.prior.file(5890, "retrieval-plan")


def load(i):
    n = 5888 + i
    path = data.prior.file(n, "attention-" + primary.MODELS[i])
    v = io.load(path, locks.PINS[n])
    m = json.loads(path.read_text())
    old = json.loads(
        data.prior.file(5871 + i, "attention-" + primary.MODELS[i]).read_text()
    )
    for k in (
        "name",
        "labels",
        "revision",
        "depth",
        "blockIndex",
        "ordinary",
        "restored",
        "scale",
        "keyBytes",
    ):
        if m[k] != old[k]:
            raise ValueError("Changed setting: " + k)
    if (
        m["run"] != n
        or m["registration"] != data.REG
        or m["source"] != SOURCE
        or m["write"] != "answer prompt token only"
        or not m["audited"]
    ):
        raise ValueError("Missing registration or audit")
    if v["logits"].shape != (3, 224, 2) or v["signal"].shape != (224,):
        raise ValueError("Expected both displays of 112 questions")
    x = io.load(data.TEXT, SOURCE)
    head, features = center.features(v)
    name = primary.MODELS[i]
    np.testing.assert_array_equal(head, x[name + "Header"])
    perm = data.prior.old.orders()[1]
    ids = np.argsort(perm).reshape(112, 2)
    w = x[name + "Theta"][ids]
    np.testing.assert_array_equal(w[:, 0], w[:, 1])
    actual = primary.pred.cal.balanced(primary.pred.ridge.grouped(v["signal"], perm))
    np.testing.assert_allclose(actual, (features * w[:, 0]).sum(-1), atol=1e-10, rtol=0)
    return v, actual


def estimate(v, signal):
    perm = data.prior.old.orders()[1]
    methods = [primary.paired(logits.astype(float), perm) for logits in v["logits"]]
    external = blend.fit(methods[1]["score"], signal)
    methods.extend([external, primary.paired(np.zeros((224, 2)), perm)])
    raw = {k: np.stack([arm[k] for arm in methods]) for k in ("prob", "score", "scale")}
    raw["beta"] = external["beta"]
    raw["ratio"] = external["ratio"]
    raw["externalDev"] = external["loss"]
    raw["retrieval"] = np.stack([blend.read_margin(v), signal])
    raw.update(primary.inspect.plan(raw["prob"]))
    common = np.random.default_rng(586303).permutation(48) < 12
    np.testing.assert_array_equal(raw["mask"][:, 0], raw["mask"][:, 1])
    raw["mask"] = np.stack([raw["mask"], np.broadcast_to(common, raw["prob"].shape)])
    return raw


def report():
    rows = [estimate(*load(i)) for i in range(2)]
    return {
        "registration": data.REG,
        "run": 5890,
        "arms": ARMS,
        "rules": primary.RULES,
        "models": primary.MODELS,
        "sources": [locks.PINS[n] for n in (5888, 5889)],
        "axes": "R5873 axes. retrieval = model,mean or frozen ridge,112 questions. first 64 are for development.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
