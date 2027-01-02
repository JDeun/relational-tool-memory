"""R8083. Fresh intervention streams crossed with all initialization pairs."""

import numpy as np
import rtm_repair_memoquotanow_policy as timing
import rtm_repair_memoquotaseed_data as base
from rtm_repair_memoquotanow_filter import infer

io, PINS = base.io, base.PINS
REG = "a7120edd1968c3995771ec81a0bc90ef18a4cc4c"
SEED = 808301
ARMS = ("delayedMargin", "nowMargin", "nowLocal", "nowBayes")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoquotapanel-{label}.json"


DEST = file(8083, "policy")


def disabled(d, y, public):
    transport = d["transport"][64:] == "mcp"
    preference = d["preferred"][64:] == "slate"
    off = y["pred"][..., 1, :]
    table = np.empty((2, 2, 2, 2), np.int16)
    for i, j in np.ndindex(2, 2):
        data = off[:, :, :, (transport == i) & (preference == j), :]
        value = data[0, 0, :, 0]
        np.testing.assert_array_equal(
            data, np.broadcast_to(value[:, None, :], data.shape)
        )
        table[i, j] = value
    return np.moveaxis(table[public[..., 0], public[..., 1]], -2, 0)


def decisions(d, y, public, audit):
    delay = timing.prior.infer(audit)
    now = infer(audit)
    results = []
    direct = None
    for i, j in np.ndindex(3, 2):
        case = {"pred": y["pred"][i, j], "direct": y["direct"]}
        table = timing.prior.catalogue(d, case)
        a = timing.prior.choose(table, public, delay["choices"])
        b = timing.prior.choose(table, public, now["choices"])
        np.testing.assert_array_equal(a[:, -1], b[:, -1])
        if direct is None:
            direct = b[..., 2, :]
        np.testing.assert_array_equal(b[..., 2, :], direct)
        policies = np.concatenate((a[..., 5:6, :, :], b[..., [5, 2, 4], :, :]), axis=3)
        results.append(np.moveaxis(policies[..., :2, :], -2, 0))
    actions = np.stack(results).reshape((3, 2) + results[0].shape)
    return {
        "public": public,
        "audit": audit,
        **delay,
        **{"now_" + k: v for k, v in now.items()},
        "actions": actions,
        "direct": direct,
        "off": disabled(d, y, public),
    }


def report():
    d = io.load(base.DEST, PINS[8071])
    y = io.load(base.file(8074, "policy"), PINS[8074])
    x = timing.prior.build(SEED)
    return {
        "run": 8083,
        "registration": REG,
        "sources": [PINS[8071], PINS[8074]],
        "seed": SEED,
        "arms": ARMS,
        "directArms": timing.ARMS,
        "layout": "Frozen choices across seed, order, model, stream, block, row, timing policy and field. Off shared across all seeds and orders. Immediate direct covers six controllers.",
    }, decisions(d, y, x["public"], x["audit"])


if __name__ == "__main__":
    io.save(DEST, *report())
