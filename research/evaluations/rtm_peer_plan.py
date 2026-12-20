"""R6036. Decisions for the unresolved mismatches only. The first repair is observed."""

import json

import numpy as np
import rtm_patch_plan as old
import rtm_peer_feed as feed

p = feed.p
d = feed.d
DEST = d.file(6036, "peer-plan")
ARMS = (
    "internal",
    "off",
    "direct",
    "external",
    "memoryOnly",
    "firstOnly",
    "noDirection",
)


def probabilities(cases, axes):
    u, h, e = cases.T
    c = 2 * p.Q[h] - 1
    d1 = np.array([[-1], [1]])
    m = u / 9
    role = axes[:, : len(cases), 0]
    prior = np.broadcast_to(c * e * m, role.shape)
    exact = c * e * role
    first = c * c * d1
    # There are no ties between |m|=integer/9 and |c|=2/7 or 6/7.
    switch = np.where(abs(m) > abs(c), np.sign(prior), d1)
    if not np.array_equal(np.sign(exact), switch):
        raise ValueError("Different direction under the simple selector")
    return [(1 + a) / 2 for a in (exact, prior, first, first * 0)]


def one(i, x, scale):
    name = d.feed.MODELS[i]
    path = d.file(6034 + i, "peerread-" + name)
    meta = json.loads(path.read_text())
    raw = d.io.load(path, d.PINS[6034 + i])
    bankpath = d.file(5979 + i, "binding-" + name)
    bank = d.io.load(bankpath, d.PINS[5979 + i])
    if not (
        meta["revision"] == json.loads(bankpath.read_text())["revision"]
        and meta["registration"] == feed.REG
        and meta["source"] == d.PINS[6033]
        and meta["ordinary"] == [6, 0]
        and meta["changed"] == 384
        and meta["ratio"] <= 0.20001
        and meta["offGap"] < 1e-3
        and all(n == 8 and error < 1e-3 for n, error in meta["live"])
    ):
        raise ValueError("Frozen reader check failed")
    for key in ("jointState", "logitsTail"):
        np.testing.assert_array_equal(raw[key][0], raw[key][2])
    axes = x[name + "_axes"]
    outside = old.external(raw, bank, axes)
    direct, past, first, ignore = probabilities(x["cases"], axes)
    hist = x["cases"][:, 1]

    def read(score, k):
        return p.attenuate(score * k, p.Q)[:, hist, np.arange(feed.COUNT)]

    def decode(phase):
        logits = p.balance(raw["logitsTail"][[phase, 1]])
        return np.stack(
            [
                read(logits[:, :, 0], scale[0]),
                read(logits[:, :, 1], scale[3]),
                direct,
                read(np.stack((outside, -outside), 1), scale[5]),
                past,
                first,
                ignore,
            ]
        )

    a = decode(0)
    np.testing.assert_array_equal(a, decode(2))
    if not np.all((a >= 0) & (a <= 1)):
        raise ValueError("Non-probability")
    return a


def report():
    x = d.io.load(feed.DEST, d.PINS[6033])
    for key, val in feed.report()[1].items():
        np.testing.assert_array_equal(x[key], val)
    scales = d.io.load(d.DEST, d.PINS[5981])["scale"]
    prob = np.stack([one(i, x, scales[i]) for i in range(2)])
    action = np.where(prob >= 0.5, 2, 1)
    for arm in (1, 4, 6):
        np.testing.assert_array_equal(action[:, arm, 0], action[:, arm, 1])
    np.testing.assert_array_equal(action[0, 2], action[1, 2])
    return {
        "run": 6036,
        "registration": feed.REG,
        "models": d.feed.MODELS,
        "arms": ARMS,
        "sources": [d.PINS[n] for n in (5979, 5980, 5981, 6033, 6034, 6035)],
        "layout": "Model, arm, first verified direction AB/BA, case in R6033 without padding. Action 1=A to B, 2=B to A.",
    }, {"prob": prob, "action": action}


if __name__ == "__main__":
    d.io.save(DEST, *report())
