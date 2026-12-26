"""R6063. Fix all sixteen actions before paired recovery comparisons."""

import numpy as np
import rtm_trace_retire_plan as old
import rtm_trace_suspend_audit as audit

feed = audit.feed
io = feed.io
PINS = feed.PINS
DEST = feed.data.data.file(6063, "suspend-plan")
ARMS = (*audit.ARMS[:5], "uniformWake", *audit.ARMS[6:]) + (
    "fixed12",
    "fixed7",
    "static",
    "discount",
    "pool",
    "always",
    "never",
)
CUT = old.CUT


def control(keys, counts):
    a = audit.INITIAL
    _, fixed = audit.ref.reference(keys, counts, a[:4], *a[4:])
    existing = old.filt.predict(keys, counts)[..., 0]
    _, check = audit.ref.reference(keys, counts, a[:4], *a[4:], forget=True)
    np.testing.assert_allclose(existing, check, atol=1e-12, rtol=0)
    direct = old.old.direct.predict(keys, counts).transpose(2, 0, 1)
    return np.stack([fixed, existing, *direct, 0 * fixed, 0 * fixed + 1])


def fitted(raw, y, prior, crossed):
    ab = np.array([old.old.calibrate(row, y) for row in raw["devX"][:5]])
    ab = np.vstack((ab, ab[0], prior))
    raw["query"][5] = crossed[2]
    score = np.vstack([old.old.predict(raw["query"][:7], ab), raw["query"][7:]])
    probability = score[:, np.argsort(feed.order())].reshape(9, 5, 256, 24)
    gap = raw["replay"][..., 0] - raw["replay"][..., 1]
    revision = old.old.predict((gap[..., 0] - gap[..., 1]) / 2, ab[0])
    np.testing.assert_array_equal(revision[0], revision[2])
    np.testing.assert_allclose(
        revision[0], probability[0, 0, :128, 12], atol=1e-5, rtol=0
    )
    sensitive = np.stack(
        [
            old.old.predict(t, ab[0])[np.argsort(feed.order())].reshape(5, feed.N, 24)
            for t in crossed[[1, 3]]
        ]
    )
    return probability, ab, revision, sensitive


def report():
    saved = io.load(audit.DEST, PINS[6062])
    for k, z in audit.report()[1].items():
        np.testing.assert_array_equal(saved[k], z)
    y = io.load(feed.DEST, PINS[6059])["devY"]
    prev = io.load(old.DEST, PINS[6049])["ab"][:, 0]
    _, keys, counts = feed.held(io.load(feed.data.DEST, PINS[6039]))
    plain = control(keys, counts).reshape(7, 5, 256, 24)
    neural = [
        fitted(audit.archived(i)[0], y, prev[i], saved["crossed"][i]) for i in range(2)
    ]
    prob = np.stack([np.concatenate([p[0], plain]) for p in neural])
    sensitive = np.stack([p[3] for p in neural])
    np.testing.assert_array_equal(
        sensitive[:, :, 3, :, :17], sensitive[:, :, 4, :, :17]
    )
    np.testing.assert_array_equal(prob[:, 0, ..., :2], prob[:, 5, ..., :2])
    if not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("Out-of-range estimate")
    use = prob < CUT
    np.testing.assert_array_equal(use[0, 9:], use[1, 9:])
    for w, t in ((1, 12), (2, 8), (3, 8), (4, 8)):
        np.testing.assert_array_equal(use[:, :, w, :, :t], use[:, :, 0, :, :t])
    np.testing.assert_array_equal(use[:, :, 3, :, :17], use[:, :, 4, :, :17])
    return {
        "run": 6063,
        "registration": feed.REG,
        "arms": ARMS,
        "threshold": CUT,
        "sources": [PINS[n] for n in (6039, 6049, 6059, 6060, 6061, 6062)],
        "layout": "Model, method, world, stream, time. First seven margins use two-parameter calibration. Joint, uniform wake, joint erasure and hidden readout share coefficients.",
    }, {
        "bothAndHide": sensitive,
        "choice": use,
        "prob": prob,
        "ab": np.stack([z[1] for z in neural]),
        "revision": np.stack([z[2] for z in neural]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
