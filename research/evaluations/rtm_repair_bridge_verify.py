"""R6155. Independent reconstruction from saved adapter, forecasts and receipts."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_bridge_detail as detail

score = detail.score
actions = score.actions
policy = score.policy
data = score.data
N = data.N
io = data.io
PINS = data.PINS
eq = np.testing.assert_array_equal


def signals(a, edge, damage=False):
    s = a["report"][N:] * np.where(a["receipt"][N:] == "", 1, -1)
    if damage:
        s[:, 0] *= -1
    canonical = np.take_along_axis(s, a["order"][N:].argsort(1), axis=1)
    pos, neg = edge
    v = np.where(canonical == 1, pos, neg).reshape(-1, 2, 3).prod(-1).mean(1)
    current = a["raw"][N:]
    return np.stack([current, current * v], 1)


def verify_model(a, z):
    close = np.testing.assert_allclose
    q = z["signals"]
    for r, damage in ((0, False), (4, True), (5, False)):
        close(q[r], signals(a, z["jointEdge"], damage), atol=2e-7, rtol=1e-6)
    eq(q[0] * [1, 0], q[1])
    eq(q[0] * [0, 1], q[2])
    eq(q[3], np.zeros_like(q[3]))
    eq(z["logits"][0], z["logits"][5])
    eq(z["states"][0], z["states"][2])
    close(detail.margin(z["logits"][:4]), z["score"][:4])
    close(
        z["capture_logits"][:12].reshape(6, 2, 2)[a["pair"][N:]],
        z["logits"][3],
        rtol=0,
        atol=0.001,
    )
    close(np.linalg.norm(z["directions"], axis=1), 1, atol=1e-6)
    for j, name in enumerate(("logistic", "outside"), 4):
        x = signals(a, z[name + "Edge"])
        x = np.column_stack([x, z["base"][a["pair"][N:]] / z["scale"]])

        def layer(t, key):
            return t @ z[key + "weight"].T + z[key + "bias"]

        pred = (
            layer(x, "logistic_")
            if j == 4
            else layer(np.tanh(layer(x, "outside_0.")), "outside_2.")
        )
        close(pred[:, 0], z["score"][j], atol=2e-5, rtol=1e-5)


def main():
    mods = (
        (6148, data),
        (6151, policy),
        (6152, actions),
        (6153, score),
        (6154, detail),
    )
    for n, m in mods:
        replay.compare(m.DEST, PINS[n], m.report()[1])
    a, p, b, z, d = [io.load(m.DEST, PINS[n]) for n, m in mods]
    for k in ("source", "context", "query"):
        if np.intersect1d(a[k][:N], a[k][N:]).size:
            raise ValueError("Seen address")
    eq(signals(a, (1, -1))[:, 1], p["paths"][N:].mean(1) * a["raw"][N:])
    for i in range(2):
        verify_model(a, policy.fitted(i)[0])
    buy = np.broadcast_to(p["buy"][..., None, None], b["seen"].shape)
    fault, error = np.indices((2, 2), dtype=int)
    eq(b["probeIndex"] != -1, buy)
    eq(b["seen"], np.where(buy, 2 * (fault ^ error) - 1, 0))
    eq(b["initial"], b["text"][b["initialIndex"]] == "")
    eq(b["success"], b["text"][b["finalIndex"]] == "")
    eq(b["success"], np.where(buy, error == 0, b["initial"]))
    eq(
        b["text"][b["probeIndex"][buy]] == "",
        np.broadcast_to(fault, buy.shape)[buy] == 1,
    )
    if not d["controls"].all():
        raise ValueError("Controls failed")
    print(
        "Checked",
        int(buy.sum()),
        "paid reports,",
        b["initial"].size * 2,
        "repair calls.",
    )
    print(
        "Eligibility", d["passed"], "unique", d["distinct"], "costs", z["avg"][:, 0, -1]
    )


if __name__ == "__main__":
    main()
