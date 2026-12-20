"""R5856. Lock both worlds and the mapping requests before invoking the new operations."""

import json

import numpy as np
import rtm_identifier_data as data
import rtm_identifier_predict as pred

io = data.io
MODELS = ("qwen", "gemma")
INPUT = "e27feb5c953ba9849c984d299ed2891eba841fe7de24807c1876e3338f475278"
LOCKS = (
    "dd41d2397cf5f15976cb0294695283e95ab351f91a5c942f7a84601b4fa7344b",
    "0266ea1eabfad64e6e39ea73af209192d890a569c1ecc3ea7335b146ce158987",
)
DEST = data.file(5856, "plan")


def load(index):
    name = MODELS[index]
    path = data.file(5854 + index, "read-" + name)
    x = io.load(data.TEXT, INPUT)
    values = io.load(path, LOCKS[index])
    meta = json.loads(path.read_text())
    if (
        meta["name"] != name
        or meta["registration"] != data.REG
        or meta["source"] != INPUT
        or meta["ordinary"] != [6, 0]
        or meta["restored"] != 0
        or meta["replayError"] > 0.001
        or max(meta["liveError"]) > 0.001
    ):
        raise ValueError("Unexpected read")
    return x, values


def reverse(text, values, orders, display):
    # Invert only historical addresses for held queries. The query tokens,
    # development-tool writes and fitted labels remain unchanged.
    one, _, two = orders
    held = one >= 64
    ids = text["ids"].copy()
    ids[held, 1:] = ids[held, 1:][:, ::-1].copy()
    v = {**values, "r": values["r"].copy()}
    v["r"][held] *= -1
    for a, b in (("h", "badH"), ("logits", "badLogits")):
        v[a] = values[a].copy()
        v[b] = values[b].copy()
        v[a][:, held] = values[b][:, held]
        v[b][:, held] = values[a][:, held]
    for name, axis in (("direct_logits", display), ("table_logits", two)):
        swap = np.where(axis >= 128, axis ^ 1, axis)
        v[name] = values[name][np.argsort(axis)[swap]]
    return {**text, "ids": ids}, v


def compute(text, values):
    orders = data.orders()
    display = data.old.orders()[1]

    def estimate(x, v):
        score, blind = pred.evidence(x, v, orders, display)
        v = pred.calibrate(score, blind)
        return {
            **v,
            **pred.schedules(v["prob"]),
            "evidence": score,
            "queryScore": blind,
        }

    ordinary = estimate(text, values)
    changed = reverse(text, values, orders, display)
    altered = estimate(*changed)
    fixed = reverse(*changed, orders, display)
    recovered = estimate(*fixed)
    for k in ordinary:
        np.testing.assert_array_equal(ordinary[k], recovered[k])
    for k in ("weight", "scale", "cv", "blendCV", "dev", "queryScore"):
        np.testing.assert_array_equal(ordinary[k], altered[k])
    for k in ("prob", "pre", "gain"):
        np.testing.assert_allclose(ordinary[k][:, ::-1], altered[k], rtol=0, atol=1e-12)
    for k in ("order", "mask", "uncertain"):
        np.testing.assert_array_equal(ordinary[k][:, ::-1], altered[k])
    return {
        **ordinary,
        "rewritten": altered["prob"],
        "restored": recovered["prob"],
        "restoredOrder": recovered["order"],
    }


def report():
    both = [compute(*load(i)) for i in range(2)]
    raw = {k: np.stack([v[k] for v in both]) for k in both[0]}
    return {
        "registration": data.REG,
        "run": 5856,
        "inputs": LOCKS,
        "arms": pred.ARMS,
        "direct": pred.DIRECT,
        "features": pred.FEATURES,
        "mixtures": pred.MIX,
        "models": MODELS,
        "q": 0.25,
        "price": 0.04,
        "maxChecks": 12,
        "axes": "prob,pre,mask,order,uncertain = model,method,observed direction,item. evidence = model,base feature,development LOO then held item,direction.",
    }, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
