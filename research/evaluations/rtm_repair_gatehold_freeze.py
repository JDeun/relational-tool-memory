"""R6741. Lock the five gates and paired reader decisions, without opening outcomes."""

import json

import numpy as np
import rtm_repair_gatehold_policy as policy

data, io, PINS, REG = policy.src, policy.io, policy.PINS, policy.REG
HEADS = ("off", "internal", "linear", "tanh", "tangent", "tangentFit", "empty")
DEST = data.file(6741, "freeze")


def check(packet, run):
    margin = run["margin"]
    if (
        margin.shape != (2, 7, 8, 2, 48, 4, 2, 16)
        or not np.isfinite(margin).all()
        or run["live"].shape != (6, 2)
        or not np.isfinite(run["live"]).all()
        or not (run["live"][:, 0] == 24).all()
        or run["live"][:, 1].max() > 1e-3
        or run["timing"].shape != (2, 16, 5)
        or run["timing"][..., 4].max() > 0.10001
    ):
        raise ValueError("Paired reader or full-check failure")
    y = packet["logits"].astype(float).reshape(8, 2, 48, 2, 2)
    diff = y[..., 0] - y[..., 1]
    base = (diff[..., 0] - diff[..., 1]) / 2
    np.testing.assert_allclose(run["zero"], base, atol=1e-3, rtol=0)
    np.testing.assert_array_equal(
        margin[:, 0], np.broadcast_to(base[..., None, None, None], margin[:, 0].shape)
    )
    np.testing.assert_array_equal(
        margin[:, 6], np.broadcast_to(margin[:, 6, ..., :1, :1, :1], margin[:, 6].shape)
    )
    return np.sign(margin).astype(np.int8)


def report():
    return seal(data, policy, 6735)


def seal(data, policy, source):
    v = io.load(policy.DEST, PINS[source + 3])
    signs = []
    for j, name in enumerate(policy.MODELS):
        f = data.file(source + 1 + j, name)
        g = data.file(source + 4 + j, "apply-" + name)
        packet = io.load(f, PINS[source + 1 + j])
        run = io.load(g, PINS[source + 4 + j])
        record = json.loads(g.read_text())
        before = json.loads(f.read_text())
        if (
            record["name"] != name
            or record["registration"] != data.REG
            or record["revision"] != before["revision"]
            or before["registration"] != data.REG
            or record["heads"] != list(HEADS)
            or not {PINS[i] for i in (6672, 6675 + j, source, source + 1 + j)}
            <= set(record["sources"])
        ):
            raise ValueError("Reader provenance")
        for key in ("task", "strength"):
            np.testing.assert_allclose(run[key], v[key][j], atol=1e-9, rtol=0)
        signs.append(check(packet, run))
    if v["active"].shape != (2, 5, 8, 2, 48) or v["ordinary"].shape != (2, 5, 24):
        raise ValueError("Wrong gate shape")
    for k in ("active", "ordinary"):
        if v[k].dtype.kind != "b" or not v[k][:, 3].all() or v[k][:, 4].any():
            raise ValueError("Gate controls changed")
    return {
        "run": source + 6,
        "registration": data.REG,
        "sources": [PINS[i] for i in range(source, source + 6)],
        "gates": policy.GATES,
        "heads": HEADS,
        "layout": "Frozen gate choices and signed, position-balanced decisions by model, seed, reader, style, role, ticket, condition, population and path. No reward table or answer keys used.",
    }, {"active": v["active"], "ordinary": v["ordinary"], "sign": np.stack(signs)}


if __name__ == "__main__":
    io.save(DEST, *report())
