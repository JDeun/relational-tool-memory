"""R5906. Freeze all eight readouts and two policies without a target replay."""

import numpy as np
import rtm_direction_audit as audit
import rtm_direction_data as data
import rtm_direction_mix as mix
import rtm_retrieval_nonlinear as nonlinear

base = data.previous
io = data.io
p = base.primary
pins = base.locks.PINS
DEST = base.data.prior.file(5906, "direction-plan")
ARMS = (
    "direction",
    "direct",
    "swapped",
    "external",
    "neutral",
    "head",
    "tanhExternal",
    "projectionExternal",
)


def read(index, x):
    name = p.MODELS[index]
    n = 5904 + index
    path = base.data.prior.file(n, "attention-" + name)
    v = io.load(path, pins[n])
    manifest = base.audit.manifest(path, pins[n])
    orig = base.audit.manifest(
        base.data.prior.file(n - 16, "attention-" + name), pins[n - 16]
    )
    for k in (
        "name",
        "revision",
        "labels",
        "ordinary",
        "audited",
        "blockIndex",
        "depth",
        "keyBytes",
        "write",
        "scale",
        "restored",
    ):
        if manifest[k] != orig[k]:
            raise ValueError("Different reading condition: " + k)
    if (
        manifest["run"] != n
        or manifest["registration"] != data.REG
        or manifest["source"] != pins[5903]
        or manifest["direction"] != "mean unit development contrasts"
        or manifest["directionBytes"] != v["directions"][0].nbytes
        or not 0 < manifest["fitSeconds"] <= manifest["seconds"]
    ):
        raise ValueError("Unregistered model run")
    old, s = base.load(index)
    checked = audit.verify(v, old, x["trainPairs"], x["fold"])
    return v, s, checked


def features(v, fold):
    h = v["lastH"].astype(float)
    d = v["directions"][fold].astype(float)
    if h.shape != d.shape or h.ndim != 2 or len(h) != 224:
        raise ValueError("Expected one direction per displayed prompt")
    hnorm = np.linalg.norm(h, axis=1)
    dnorm = np.linalg.norm(d, axis=1)
    if not (hnorm > 0).all() or not (dnorm > 0).all():
        raise ValueError("Undefined cosine")
    cosine = (h * d).sum(1) / (hnorm * dnorm)
    perm = base.data.prior.old.orders()[1]
    return np.stack(
        [
            p.pred.cal.balanced(p.pred.ridge.grouped(row, perm))
            for row in (np.tanh(v["signal"]), cosine)
        ]
    )


def prepare(v, s, fold, old, ext):
    initial = base.estimate(v, s)
    for k in ("prob", "score", "scale"):
        np.testing.assert_array_equal(initial[k][[1, 3, 4]], old[k][[1, 3, 4]])
    feat = features(v, fold)
    np.testing.assert_array_equal(feat[0], ext["tanh"])
    best = mix.fit(initial["score"][1], *feat)
    out = {"features": feat, "retrieval": initial["retrieval"]}
    for k in ("rms", "ratio", "beta", "loss"):
        out["fit_" + k] = best[k]
    for k in ("prob", "score", "scale"):
        extra = np.stack([old[k][0], ext[k][1] if k == "prob" else ext[k], best[k]])
        out[k] = np.concatenate([initial[k], extra])
    out.update(p.inspect.plan(out["prob"]))
    np.testing.assert_array_equal(out["mask"][:, 0], out["mask"][:, 1])
    common = np.broadcast_to(old["mask"][1, 0], out["prob"].shape)
    out["mask"] = np.stack([out["mask"], common])
    np.testing.assert_array_equal(
        out["mask"][:, [1, 3, 4, 5]], old["mask"][:, [1, 3, 4, 0]]
    )
    np.testing.assert_array_equal(out["mask"][:, 6], ext["mask"][:, 1])
    return out


def report():
    x = io.load(data.DEST, pins[5903])
    initial = io.load(base.DEST, pins[5890])
    ext = io.load(nonlinear.DEST, pins[5893])
    checks = []
    rows = []
    for i in range(2):
        v, s, verified = read(i, x)
        checks.append(verified)
        rows.append(
            prepare(
                v,
                s,
                x["fold"],
                {k: z[i] for k, z in initial.items()},
                {k: z[i] for k, z in ext.items()},
            )
        )
    return {
        "run": 5906,
        "registration": data.REG,
        "sources": [pins[n] for n in (5890, 5893, 5903, 5904, 5905)],
        "models": p.MODELS,
        "arms": ARMS,
        "rules": p.RULES,
        "audit": checks,
        "axes": "prob model,arm,orientation,item. mask adds inspection after model. features model,tanh or cosine,request. fit_loss model,tanh coefficient,cosine coefficient,scale.",
    }, {k: np.stack([row[k] for row in rows]) for k in rows[0]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
