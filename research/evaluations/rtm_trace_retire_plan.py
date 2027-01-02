"""R6049. Compare the new and saved readers on identical unseen inputs."""

import numpy as np
import rtm_trace_filter as filt
import rtm_trace_plan as old
import rtm_trace_retire_feed as feed

data = feed.data
io = feed.io
PINS = feed.PINS
DEST = data.data.file(6049, "retire-plan")
ARMS = old.ARMS + ("switch", "stableBayes", "original")
CUT = old.CUT


def one(i, x, ab):
    name = feed.MODELS[i]
    model = data.data.file(6047 + i, "retire-" + name)
    raw = io.load(model, PINS[6047 + i])
    prior = io.load(data.data.file(6041 + i, "trace-" + name), PINS[6041 + i])
    np.testing.assert_array_equal(raw["draw"], prior["draw"])
    for k in ("mlpInput", "residual", "gate", "logits"):
        np.testing.assert_allclose(raw[k], prior[k], atol=1e-5, rtol=0)
    scores, fit, alt = old.readout(i, x, raw, model, feed, 6046, feed.REG, feed.N)
    prev = old.predict(raw["prior"], ab)[np.argsort(feed.order())]
    return scores, fit, alt, prev.reshape(1, len(feed.WORLDS), feed.N, 24)


def report():
    v = io.load(data.DEST, PINS[6039])
    x = io.load(feed.DEST, PINS[6046])
    ab = io.load(old.DEST, PINS[6043])["ab"][:, 0]
    r, k, c = feed.held(v)
    controls = old.policies(k, c, r["error"])
    added = filt.predict(k, c).transpose(2, 0, 1).reshape(2, *r["error"].shape)
    results = [one(i, x, ab[i]) for i in range(2)]
    prob = np.stack(
        [np.concatenate([a, controls, added, prior]) for a, _, _, prior in results]
    )
    if not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("Invalid probability")
    choices = prob < CUT
    np.testing.assert_array_equal(choices[0, 5:14], choices[1, 5:14])
    for w, t in ((1, 12), (2, 8), (3, 12), (4, 8)):
        np.testing.assert_array_equal(choices[:, :, w, :, :t], choices[:, :, 0, :, :t])
    return {
        "run": 6049,
        "registration": feed.REG,
        "arms": ARMS,
        "sources": [PINS[n] for n in (6039, 6041, 6042, 6043, 6046, 6047, 6048)],
        "layout": "Model, policy, condition, fresh stream, group. Prior policy uses old weights and old calibration. Static exact-rate Bayes and oracle are diagnostic.",
    }, {
        "prob": prob,
        "choice": choices,
        "ab": np.stack([a[1] for a in results]),
        "revision": np.stack([a[2] for a in results]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
