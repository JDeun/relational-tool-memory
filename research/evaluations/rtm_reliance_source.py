"""Reconstruct shuffled displays and signed transfers from sealed numeric captures."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_exemplar_data as base
import rtm_exemplar_seal as seal
import rtm_exemplar_trial as trial
import rtm_reliance_data as data
import rtm_reliance_links as links
from rtm_prefix_locks import PINS

io = data.io
OBS = "20862a059d8b9b77d2b2f588d270234e51fde20357b94fc1517d1fa17a1bc65c"


def check(i, v, m):
    name = base.plan.MODELS[i]
    prev = base.metadata(i)
    if (
        m["registration"] != data.REG
        or m["run"] != 5942 + i
        or m["name"] != name
        or m["source"] != PINS[5941]
        or m["ordinary"] != [6, 0]
        or m["revision"] != prev["revision"]
        or m["residualError"] > 0.001
    ):
        raise ValueError("Changed frozen read")
    errors = []
    for prefix, key, n in (("", "question", 192), ("record_", "records", 144)):
        group = m[key]
        for k in ("softcap", "tokenIds"):
            if group[k] != prev["question"][k]:
                raise ValueError("Different answer projection")
        if sum(r for r, _ in group["batches"]) != n or v[
            prefix + "lengths"
        ].sum() != len(v[prefix + "tokens"]):
            raise ValueError("Missing tokens")
        a = v[prefix + "projected"]
        cap = group["softcap"]
        out = cap * np.tanh(a / cap) if cap else a
        expected = v[prefix + "logits"]
        if expected.shape != (n, 2) or not np.isfinite(expected).all():
            raise ValueError("Invalid choices")
        np.testing.assert_allclose(out, expected, rtol=0, atol=0.001)
        errors.append(float(np.max(abs(out - expected))))
    return errors


def assemble(i):
    x = base.build(i)
    y = trial.training(x)
    name = base.plan.MODELS[i]
    path = data.file(5942 + i, "reliance-" + name)
    v = io.load(path, PINS[5942 + i])
    check(i, v, json.loads(path.read_text()))
    raw = io.load(data.DEST, OBS)
    text = io.load(data.TEXT, PINS[5941])
    for k, expected in data.pack(raw["notes"], raw["messages"]).items():
        np.testing.assert_array_equal(text[k], expected)
    _, _, p, r = data.order()
    loc = np.argsort(p).reshape(24, 4, 2)
    ix = np.argsort(r).reshape(24, 6)
    incoming = {
        "notes": raw["notes"],
        "messages": raw["messages"],
        "prompts": text["prompts"][loc],
        "noteH": v["record_mlpInput"][ix[:, 2:]],
        "errorH": v["record_mlpInput"][ix[:, :2]],
        **{k: v[k][loc] for k in base.FIELDS},
    }
    for k, a in incoming.items():
        x[k] = np.concatenate([x[k], a])
    if len(set(x["prompts"].ravel())) != 512:
        raise ValueError("Duplicate displays")
    return x, y


def build(i):
    x, y = assemble(i)
    z = links.relation_features(x["notes"], x["noteH"], x["mlpInput"])
    values = links.learn(z, y)
    return x, values


def payload(i):
    x, info = build(i)
    arrays = {k: x[k] for k in seal.INPUTS}
    meta = {
        **base.metadata(i),
        "run": 5944 + i,
        "source": PINS[5942 + i],
        "registration": data.REG,
        "seal": seal.digest(arrays),
    }
    return meta, {**arrays, "related": info["related"]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    name = sys.argv[1]
    folder = Path(sys.argv[2])
    folder.mkdir(exist_ok=True, parents=True)
    io.save(folder / (name + ".json"), *payload(base.plan.MODELS.index(name)))
