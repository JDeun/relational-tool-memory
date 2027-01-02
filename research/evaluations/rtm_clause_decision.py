"""R5981. Validate fitted writes and lock one-bit decisions for the crossed clauses."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_clause_feed as feed
import rtm_clause_memory as memory
import rtm_clause_memory_audit as audit
import rtm_dispatch_policy as policy

io, file, PINS = feed.io, feed.file, feed.PINS
DEST = file(5981, "binding-plan")
ARMS = (
    "joint",
    "episode",
    "relation",
    "off",
    "product",
    "external",
    "linear",
    "always",
    "ignore",
)
SIGN = np.array([1.0, -1.0, -1.0, 1.0])


def validate(i, v, m):
    name = feed.MODELS[i]
    meta, x = feed.build(name)
    if not (
        all(
            m[k] == meta[k]
            for k in ("registration", "name", "source", "run", "revision")
        )
        and m["arms"] == [*ARMS[:4], "role", "event"]
        and m["seed"] == 5976
        and m["steps"] == 48
        and m["ordinary"] == [6, 0]
        and m["maxRatio"] <= 0.20001
        and m["liveIndices"]
        and max(m["liveErrors"]) <= 1e-3
        and 0 <= m["internalParams"] - m["externalParams"] < 5
    ):
        raise ValueError("Mismatch in adapter run")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{name}.json"
        io.save(path, meta, x)
        if io.sha(path) != m["feed"]:
            raise ValueError("Different writer input")
    for k, z in memory.retrieve(x["record"], x["index"]).items():
        np.testing.assert_allclose(v[k], z, rtol=1e-9, atol=1e-10)
    err = audit.check(x["record"], x["index"], v["episode"], v["relation"])
    for k in ("logits", "state"):
        np.testing.assert_array_equal(v[k][0], v[k][2])
    np.testing.assert_allclose(np.linalg.norm(v["directions"], axis=-1), 1, atol=2e-6)
    np.testing.assert_array_equal(v["original"], x["logits"])
    margin = policy.balance(x["logits"].astype(float))
    features = np.column_stack(
        (v["axes"][0], margin / np.sqrt(np.mean(margin[:64] ** 2)))
    )
    np.testing.assert_allclose(v["features"], features, atol=1e-6, rtol=1e-6)
    hidden = np.tanh(
        v["features"].astype(float) @ v["ext_0_weight"].T + v["ext_0_bias"]
    )
    y = hidden @ v["ext_2_weight"].T + v["ext_2_bias"]
    np.testing.assert_allclose(v["external"], y[:, 0], atol=3e-5, rtol=1e-5)
    off = float(abs(v["logits"][:, 3] - v["original"]).max())
    if off > 1e-3 or not np.isfinite(off):
        raise ArithmeticError("No-write discrepancy")
    changed = (v["state"][0] != v["state"][1]).any(-1)
    return {"memory": err, "off": off, "hiddenChanged": int(changed.sum())}


def calibrated(margins):
    if margins.shape != (7, 2, 192) or not np.isfinite(margins).all():
        raise ValueError("Invalid orientations")
    idx = np.argsort(feed.shuffle())[64:96]
    y = np.outer([1.0, -1.0], np.tile(SIGN, 8))
    loss = np.logaddexp(
        0, -margins[:, :, idx][:, None] * policy.T[None, :, None, None] * y
    ).mean((2, 3))
    m = {"margins": margins, "validation": loss, "scale": policy.T[loss.argmin(-1)]}
    return {**m, **policy.plan(m)}


def controls(v):
    product = v["axes"][0].prod(-1)
    features = np.column_stack([product, v["features"][:, 2]])
    z = features[:64]
    w = np.linalg.solve(z.T @ z + 0.25 * np.eye(2), z.T @ np.tile(SIGN, 16))
    raw = policy.balance(v["original"])
    outside = np.stack(
        [policy.orient(x) for x in (raw, product, v["external"], features @ w)]
    )
    return w, outside


def compute(v):
    w, ext = controls(v)
    # Keep negative orientation anchored. Only the positive branch is restored.
    y = policy.balance(v["logits"])
    result = []
    for phase in (0, 2):
        scores = np.concatenate([y[[phase, 1], :3].transpose(1, 0, 2), ext])
        result.append(calibrated(scores))
    for k, z in result[0].items():
        np.testing.assert_array_equal(z, result[1][k])
    interaction = y[:2, 0] - y[:2, 4] - y[:2, 5] + y[:2, 3]
    return {
        **result[0],
        "linear": w,
        "axes": v["axes"],
        "unbound": y[:2, 0] - interaction,
        "interaction": interaction,
        "separate": y[:2, 4:6],
    }


def one(i):
    path = file(5979 + i, "binding-" + feed.MODELS[i])
    v = io.load(path, PINS[5979 + i])
    return validate(i, v, json.loads(path.read_text())), compute(v)


def report():
    reviews, rows = zip(*(one(i) for i in range(2)), strict=True)
    return {
        "run": 5981,
        "registration": feed.REG,
        "models": feed.MODELS,
        "sources": [PINS[n] for n in range(5976, 5981)],
        "arms": ARMS,
        "reviews": reviews,
        "axes": "decisions=model,arm,history,notice,family,triple. Margins=model,arm,orientation,notice. Interaction is joint minus two isolated interventions plus off.",
    }, {
        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
        "history": policy.HISTORY,
        "q": policy.Q,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
