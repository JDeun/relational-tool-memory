"""R6163. Replay counterfactual labels, fitted weights and the stress-test law."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_balance_detail as detail
import rtm_repair_bridge_verify as verify

score = detail.score
actions = score.actions
policy = detail.policy
io = detail.io
data = detail.data
PINS = detail.PINS
N = data.N
eq = np.testing.assert_array_equal


def pairs(a):
    x = policy.cohort(a, 0)
    y = policy.cohort(a, 1)
    sel = np.arange(N).reshape(-1, 32)
    src, dst = sel[:, :16].flatten(), sel[:, 16:].flatten()
    for key, v in y.items():
        eq(v[N:], x[key][N:])
        eq(v[src], x[key][src])
        expected = x[key][src]
        if key in ("report", "train"):
            expected = -expected
        eq(v[dst], expected)
    paths = policy.base.paths(y)
    eq(paths[src], -paths[dst])
    eq((y["train"] == y["raw"][:N]).reshape(-1, 32).sum(1), np.full(48, 16))
    if np.intersect1d(x["source"][:N], x["source"][N:]).size:
        raise ValueError("Training/test overlap")


def receipts(p, b):
    fault, error = np.indices((2, 2))
    for j in range(2):
        v = score.slice_rows(b, j)
        buy = np.broadcast_to(p["buy"][j, ..., None, None], v["seen"].shape)
        eq(v["seen"], np.where(buy, 2 * (fault ^ error) - 1, 0))
        eq(v["probeIndex"] >= 0, buy)
        eq(
            v["text"][v["probeIndex"][buy]] == "",
            np.broadcast_to(fault, buy.shape)[buy] == 1,
        )
        eq(v["text"][v["initialIndex"]] == "", v["initial"])
        eq(v["text"][v["finalIndex"]] == "", v["success"])
        eq(
            v["initial"],
            np.broadcast_to(
                p["first"][j, ..., None, None] == fault, v["initial"].shape
            ),
        )
        eq(v["success"], np.where(buy, error == 0, v["initial"]))


def main():
    mods = (
        (6156, data),
        (6159, policy),
        (6160, actions),
        (6161, score),
        (6162, detail),
    )
    for n, m in mods:
        replay.compare(m.DEST, PINS[n], m.report()[1])
    a, p, b, s, d = [io.load(m.DEST, PINS[n]) for n, m in mods]
    np.testing.assert_allclose(d["avg"], np.einsum("rtmapk->rtmak", s["per"]) / 3)
    pairs(a)
    receipts(p, b)
    for i in range(2):
        z, meta = policy.fitted(i)
        old, prior = policy.base.fitted(i)
        if meta["revision"] != prior["revision"]:
            raise ValueError("Changed checkpoint")
        for j in range(2):
            verify.verify_model(policy.cohort(a, j), score.slice_rows(z, j))
        for key in (
            "jointEdge",
            "directions",
            "outsideEdge",
            "logisticEdge",
            "jointLoss",
        ):
            np.testing.assert_allclose(old[key], z[key][0], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(s["floor"], [0.08760938, 0.14])
    np.testing.assert_allclose(d["avg"][:, :, :, 8, -1], 0.14)
    if not d["controls"].all() or np.max(s["error"]) > 1e-12:
        raise ValueError("Audit failed")
    print(
        "Matched replay, purchases",
        np.count_nonzero(b["seen"]),
        "repairs",
        2 * b["initial"].size,
    )
    print("Pass", d["passed"], "unique", d["unique"])


if __name__ == "__main__":
    main()
