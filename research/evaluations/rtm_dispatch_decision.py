"""R5966. Audit both writers and freeze all action choices ahead of scoring."""

import json
import tempfile
from pathlib import Path

import numpy as np
import rtm_dispatch_feed as feed
import rtm_dispatch_memory as memory
import rtm_dispatch_memory_audit as audit
import rtm_dispatch_policy as policy

io = feed.io
file = feed.release.prior.data.file
PINS = feed.PINS
DEST = file(5966, "decision-plan")


def validate(i, v, m):
    name = feed.MODELS[i]
    meta, x = feed.build(name)
    if (
        not all(
            m[k] == meta[k]
            for k in ("registration", "name", "source", "run", "revision")
        )
        or m["ordinary"] != [6, 0]
        or m["steps"] != 32
        or m["arms"] != list(policy.ARMS[:4])
        or max(m["liveErrors"]) > 1e-3
    ):
        raise ValueError("Unverified adapter")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / f"{name}.json"
        io.save(path, meta, x)
        if io.sha(path) != m["feed"]:
            raise ValueError("Changed adapter inputs")
    for k, a in memory.features(x).items():
        np.testing.assert_allclose(a, v[k], rtol=1e-9, atol=1e-10)
    discrepancy = audit.check(
        x["record"], x["mlpInput"].astype(float).mean(1), v["episode"], v["relation"]
    )
    for tag, key in (("joint", "code"), ("external", "direct")):
        h = np.tanh(v["features"] @ v[tag + "_0_weight"].T + v[tag + "_0_bias"])
        scalar = h @ v[tag + "_2_weight"].T + v[tag + "_2_bias"]
        np.testing.assert_allclose(scalar[:, 0], v[key], atol=3e-6, rtol=1e-6)
    for k in ("state", "logits"):
        np.testing.assert_array_equal(v[k][0], v[k][2])
    delta = abs(v["logits"][:, 3] - x["logits"]).max()
    if not np.isfinite(delta) or delta > 1e-3:
        raise ValueError("No-write drift")
    changed = np.any(v["state"][0] != v["state"][1], axis=-1)
    mag = np.linalg.norm(x["mlpInput"].astype(float), axis=-1)
    if np.any(abs(v["step"]) > 0.100001 * mag):
        raise ValueError("Activation cap")
    return {
        "auditError": discrepancy,
        "noWriteError": float(delta),
        "hiddenChanged": int(changed.sum()),
    }


def one(i):
    path = file(5964 + i, "adapter-" + feed.MODELS[i])
    v = io.load(path, PINS[5964 + i])
    review = validate(i, v, json.loads(path.read_text()))
    # Only the 16 calibration locations are unshuffled here.
    calib = np.argsort(feed.shuffle())[40:56]
    m = policy.margins(v, calib)
    result = policy.plan(m)
    # Check restored decisions after replaying the corrected branch.
    restored = {**v, "logits": v["logits"][[2, 1, 0]]}
    again = policy.plan(policy.margins(restored, calib))
    for k in result:
        np.testing.assert_array_equal(result[k], again[k])
    return review, {**m, **result}


def report():
    meta, rows = zip(*(one(i) for i in range(2)), strict=True)
    return {
        "run": 5966,
        "registration": feed.REG,
        "sources": [PINS[n] for n in range(5961, 5966)],
        "arms": policy.ARMS,
        "models": feed.MODELS,
        "reviews": meta,
        "axes": "decisions=model,arm,history,shuffled notice,family,(probe,no,yes). Prob replaces family and triple with state. First seven arms calibrated. Margins=model,arm,orientation,shuffled notice.",
    }, {
        **{k: np.stack([a[k] for a in rows]) for k in rows[0]},
        "history": policy.HISTORY,
        "q": policy.Q,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
