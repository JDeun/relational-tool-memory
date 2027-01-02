"""R6062. Audit the learned state against an independent likelihood recursion."""

import json

import numpy as np
import rtm_trace_suspend_feed as feed
import rtm_trace_suspend_ordinary as ordinary
import rtm_trace_suspend_reference as ref

io = feed.io
PINS = feed.PINS
DEST = feed.data.data.file(6062, "suspend-audit")
ARMS = (
    "joint",
    "episode",
    "relation",
    "off",
    "outside",
    "forget",
    "previous",
    "formula",
    "trained",
)
WAKE = (
    "48a6762c7ec2177ebf39de63dff26b389db5de19f6154d581221526aa0946504",
    "0c0468e21f300e884893b8a412a483e1c8be1979f7873c78a151b19ad3304b82",
)
INITIAL = np.array([0.92, 0.025, 0.02, 0.035, 0.15, 1.0])


def archived(i):
    f = feed.data.data.file(6060 + i, "suspend-" + feed.MODELS[i])
    return io.load(f, PINS[6060 + i]), json.loads(f.read_text())


def parameters(raw, key):
    first = raw[key + "_memory.log_active"]
    a = np.exp(first - first.max())
    b = np.array(
        [raw[key + "_memory.log_return"].item(), raw[key + "_memory.log_power"].item()]
    )
    out = np.concatenate([a / a.sum(), np.array([1.0, 2.0]) / (1 + np.exp(-b))])
    np.testing.assert_allclose(out, raw[key + "Dynamics"], atol=1e-12, rtol=0)
    return out


def audit(i, k, c):
    v, m = archived(i)
    prior = io.load(
        feed.data.data.file(6047 + i, "retire-" + feed.MODELS[i]), PINS[6047 + i]
    )
    if not (
        m["registration"] == feed.REG
        and m["source"] == PINS[6059]
        and m["revision"] == json.loads(feed.DEST.read_text())["revisions"][i]
        and m["arms"] == list(ARMS)
        and m["offGap"] < 1e-3
        and m["ratio"] <= 0.20001
        and m["ordinary"] == [6, 0]
        and m["generalLive"][0] > 0
        and m["generalLive"][1] < 1e-3
        and all(n == 8 and gap < 1e-3 for n, gap in m["live"])
        and 0 <= m["sizes"]["joint"] - m["sizes"]["outside"] < 54
    ):
        raise ValueError("Model or training mismatch")
    np.testing.assert_array_equal(v["draw"], prior["draw"])
    for name in ("gate", "residual", "mlpInput", "logits"):
        np.testing.assert_allclose(v[name], prior[name], atol=1e-5, rtol=0)
    for name in ("state", "replay"):
        np.testing.assert_array_equal(v[name][0], v[name][2])
    metrics = ordinary.measure(*v["general_logits"])
    for name, val in metrics.items():
        np.testing.assert_array_equal(v["general_" + name], val)
    path = feed.data.data.file(6062, "wake-" + feed.MODELS[i])
    w = io.load(path, WAKE[i])["query"]
    extra = json.loads(path.read_text())
    if (
        extra["source"] != PINS[6060 + i]
        or extra["inputs"] != PINS[6059]
        or extra["revision"] != m["revision"]
        or extra["arms"] != ["joint", "both", "wake", "hide"]
    ):
        raise ValueError("Wrong wake control")
    np.testing.assert_allclose(w[:2], v["query"][[0, 5]], rtol=0, atol=1e-5)
    h = w[:, np.argsort(feed.order())].reshape(4, 5, feed.N, 24)
    np.testing.assert_array_equal(h[[0, 3], ..., :2], h[[2, 1], ..., :2])
    theta = np.stack([parameters(v, key) for key in ("joint", "outside", "direct")])
    unshuffle = np.argsort(feed.order())
    errors = []
    for j, column in ((0, 7), (2, 8)):
        a = theta[j]
        belief, p = ref.reference(k, c, a[:4], *a[4:])
        errors.append(abs(p.ravel() - v["query"][column, unshuffle]).max())
        if j == 0:
            errors.append(
                abs(belief.reshape(-1, 12) - v["queryPrior"][unshuffle]).max()
            )
    if not np.all(np.array(errors) < 1e-11):
        raise ValueError("Independent likelihood calculation differs")
    return {
        "crossed": w,
        "dynamics": theta,
        "gap": np.array(errors),
        "ordinaryCount": metrics["count"],
        "ordinaryFlip": metrics["flipCount"],
        "lost": metrics["lostCount"],
        "gained": metrics["gainedCount"],
        "offLogit": metrics["maxLogit"],
        "pairedByLanguage": metrics["paired"].reshape(3, 2, 12).sum(-1),
    }


def report():
    raw = io.load(feed.data.DEST, PINS[6039])
    _, keys, counts = feed.held(raw)
    result = [audit(i, keys, counts) for i in range(2)]
    return {
        "run": 6062,
        "wake": WAKE,
        "registration": feed.REG,
        "sources": [PINS[n] for n in (6039, 6047, 6048, 6059, 6060, 6061)],
        "layout": "Model, joint/external/pure direct, stay/flip/move/suspend/reactivate/beta. Ordinary: base/no-write/forced, language Korean then English.",
    }, {k: np.stack([z[k] for z in result]) for k in result[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
