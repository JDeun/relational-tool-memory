"""R5738. Replay centered classifier scores against a causal moving class prior."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_center as center
import rtm_carry_online_budget_confirmation_source_service_mask as mask

score, policy = mask.score, mask.policy
REG = "12315f00f68ef5c7f1eb1dfa82536cf0f60044f6"
DEST = score.path(5738, "center")
FLOWS = ("research", "service")
SOURCES = (
    (5731, "validation", score.VALIDATION),
    (5732, "test", policy.TEST),
    (5735, "transfer", mask.LOCK),
)
ARMS = (*score.ARMS, "baseline", "original")
REQUIRED = (
    "baseline",
    "original",
    "jointOff",
    "main",
    "preMLP",
    "coefficients",
    "direct",
    "knn64",
    "recent",
)
GROUPS = ("all", "pr", "push", "early")
KEYS = (
    "run",
    "registration",
    "sources",
    "training",
    "arms",
    "required",
    "groups",
    "flows",
    "names",
    "seeds",
    "fields",
    "margin",
    "fee",
    "factor",
)


def load_flow(sources):
    rows = []
    for n, label, lock in sources:
        p = score.path(n, label)
        score.source.prev.verify(p, lock)
        with np.load(p.with_suffix(".npz")) as f:
            np.testing.assert_array_equal(f["arms"], score.ARMS)
            np.testing.assert_array_equal(f["names"], score.BONES)
            np.testing.assert_array_equal(f["seeds"], score.live.SEEDS)
            np.testing.assert_array_equal(
                np.searchsorted(f["limits"], f["duration"]), f["y"]
            )
            rows.append(
                {
                    k: f[k]
                    for k in ("start", "duration", "ids", "pr", "probs", "y", "head")
                }
            )
    v = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    n = len(v["start"])
    if any(len(np.unique(v[k])) != n for k in ("ids", "head")):
        raise ValueError("Duplicate prediction targets")
    np.testing.assert_array_equal(np.lexsort((v["ids"], v["start"])), np.arange(n))
    return v


def audit(v, prior, r):
    """Replay from completion order, using ratios instead of centered softmax."""
    end = v["start"] + v["duration"]
    ordered = np.lexsort((v["ids"], end))
    switch = 0
    logp = np.log(v["probs"])
    for i, t in enumerate(v["start"]):
        if i == 0 or v["pr"][i - 1] != v["pr"][i]:
            switch = i
        done = ordered[end[ordered] < t]
        previous = done[-32:]
        history = r["history"][i]
        np.testing.assert_array_equal(history[history >= 0], previous[::-1])
        if r["early"][i] != (np.sum(done >= switch) < 32):
            raise ValueError("Incorrect event window")
        count = np.bincount(v["y"][previous], minlength=3)
        base = (count + 4 * prior) / (len(previous) + 4)
        np.testing.assert_allclose(r["baseline"][i], base, atol=1e-14, rtol=0)
        pred = np.broadcast_to(base, v["probs"][i].shape)
        if len(previous) >= 4:
            ratio = v["probs"][i] / np.exp(logp[previous].mean(0))
            pred = base * np.sqrt(np.sqrt(ratio))
            pred /= pred.sum(-1, keepdims=True)
        np.testing.assert_allclose(pred, r["adjusted"][i], atol=1e-12, rtol=0)


def requirements(diff, ci, eligible):
    passed = (diff >= score.MARGIN) & (ci[..., 0] > 0) & eligible
    required = [ARMS.index(k) - 1 for k in REQUIRED]
    return passed, passed[..., required].all(-1)


def evaluate(v, prior):
    r = center.predict(v, prior)
    audit(v, prior, r)
    p = r["adjusted"]
    shape = (*p.shape[:3], 1, 3)
    base = np.broadcast_to(r["baseline"][:, None, None, None, :], shape)
    np.testing.assert_allclose(
        p[..., ARMS.index("frequency"), :], base[..., 0, :], atol=1e-13, rtol=0
    )
    predictions = np.concatenate((p, base, v["probs"][..., :1, :]), axis=3)
    values = score.loss.score(predictions, v["y"])
    restored = ARMS.index("restored")
    np.testing.assert_array_equal(values[..., 0, 3], values[..., restored, 3])
    error = float(np.abs(p[..., 0, :] - p[..., restored, :]).max())
    if error > 1e-8:
        raise ArithmeticError("Restoration failed")
    flags = (np.ones(len(p), bool), v["pr"], ~v["pr"], r["early"])
    counts = [int(g.sum()) for g in flags]
    hours = [len(np.unique(v["start"][g] // 3600)) for g in flags]
    means = np.stack(
        [values[g].mean(0) if g.any() else np.full_like(values[0], -1.0) for g in flags]
    )
    delta = values[..., 1:, 0] - values[..., :1, 0]
    ci = score.loss.bootstrap(delta, v["start"])
    eligible = counts[0] >= 100 and hours[0] >= 12
    diff = delta.mean(0)
    passed, cells = requirements(diff, ci, eligible)
    doc = {
        "counts": counts,
        "hours": hours,
        "eligible": eligible,
        "restoredError": error,
        "passAll": bool(cells.all()),
        "passedCells": cells.tolist(),
        "means": means.tolist(),
        "difference": diff.tolist(),
        "interval": ci.tolist(),
    }
    raw = {
        **r,
        "ids": v["ids"],
        "values": values,
        "means": means,
        "difference": diff,
        "interval": ci,
        "passed": passed,
        "cells": cells,
    }
    return doc, raw


def report():
    score.source.prev.verify(score.train.DEST, score.fit.LOCK)
    with np.load(score.train.RAW) as f:
        prior = (np.bincount(f["y"], minlength=3) + 1) / (len(f["y"]) + 3)
    doc = {
        "run": 5738,
        "registration": REG,
        "sources": [k[-1] for k in SOURCES],
        "training": score.fit.LOCK,
        "arms": ARMS,
        "required": REQUIRED,
        "groups": GROUPS,
        "flows": FLOWS,
        "names": score.BONES,
        "seeds": score.live.SEEDS,
        "fields": score.loss.FIELDS,
        "margin": score.MARGIN,
        "fee": score.loss.FEE,
        "factor": 0.25,
        "prior": prior.tolist(),
        "draws": 5000,
        "bootstrapSeed": 573200,
        "axes": {
            "history": "row then indices in reverse completion order, -1 padding",
            "adjusted/residual": "row model seed method class, excludes baseline and original",
            "values": "row model seed method field",
            "means": "group model seed method field, -1 when absent",
            "interval/difference": "model seed control minus adjusted hidden loss [bounds]",
            "cells": "model seed, must beat every required control",
        },
    }
    raw = {"prior": prior}
    for name, sources in zip(FLOWS, (SOURCES[:2], SOURCES[2:]), strict=True):
        doc[name], r = evaluate(load_flow(sources), prior)
        raw.update({name + "_" + k: a for k, a in r.items()})
    doc["passAll"] = all(doc[k]["passAll"] for k in FLOWS)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
