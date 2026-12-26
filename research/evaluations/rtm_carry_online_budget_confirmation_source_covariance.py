"""R5757. Project centered class memory onto archived feature vectors."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_inputs as inputs

replay = inputs.replay
score = inputs.score
REG = "6f5603f930fc73cc0ff4817c250ed86fac2ce090"
DEST = score.path(5757, "covariance")
ARMS = (
    "hidden",
    "preMLP",
    "coefficients",
    "product",
    "raw",
    "rotated",
    "off",
    "restored",
)
REQUIRED = ("raw", "product", "rotated", "off")
KEYS = (
    "run",
    "registration",
    "arms",
    "required",
    "flows",
    "names",
    "seeds",
    "fields",
    "margin",
    "fee",
)


def normalize(x):
    if x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError("Invalid feature vectors")
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm != 0)


def memory(x, y, history, prior):
    """Compute class-conditioned memory with normalized 16D vector rows."""
    if x.shape[0] != len(y) or history.shape != (len(y), 32) or x.shape[-1] != 16:
        raise ValueError("Expected aligned histories")
    unit = normalize(x)
    query = unit.reshape(len(x), -1, 16)
    classes = np.eye(3)[y]
    base = np.empty((len(y), 3))
    cov = np.zeros((*query.shape[:2], 3, 16))
    rotated = np.zeros_like(cov)
    proof = np.empty(cov.shape[:-1])
    for i, row in enumerate(history):
        idx = row[row >= 0]
        if (idx >= i).any() or len(idx) != len(np.unique(idx)):
            raise ValueError(
                "A history must contain only distinct earlier observations"
            )
        n = len(idx)
        outcomes = classes[idx]
        base[i] = (outcomes.sum(0) + 4 * prior) / (4 + n)
        proof[i] = base[i]
        if not n:
            continue
        past = query[idx]
        centered = (past - past.mean(axis=0)) / (4 + n)
        wrong = np.roll(outcomes, 1, axis=0)
        cov[i] = np.einsum("nkd,nc->kcd", centered, outcomes)
        rotated[i] = np.einsum("nkd,nc->kcd", centered, wrong)
        restored = np.einsum("nkd,nc->kcd", centered, np.roll(wrong, -1, axis=0))
        if not np.array_equal(cov[i], restored):
            raise ArithmeticError("Correction failed")
        sims = np.einsum("nkd,kd->nk", past, query[i])
        weight = 1 + 0.5 * (sims - sims.mean(axis=0))
        if (
            weight.min() < -1e-13
            or weight.max() > 2 + 1e-13
            or abs(weight.sum(0) - n).max() > 1e-12
        ):
            raise ArithmeticError("Nonconserving weights")
        proof[i] = (weight.T @ outcomes + 4 * prior) / (4 + n)

    def project(state):
        return base[:, None] + 0.5 * np.einsum("nkcd,nkd->nkc", state, query)

    prob = project(cov)
    np.testing.assert_allclose(prob, proof, rtol=0, atol=1e-13)
    np.testing.assert_allclose(cov.sum(axis=2), 0, rtol=0, atol=1e-13)
    shape = (*x.shape[:-1], 3)
    return {
        "base": base,
        "query": unit,
        "relation": cov.reshape(*shape, 16),
        "rotated": rotated.reshape(*shape, 16),
        "prob": prob.reshape(shape),
        "damaged": project(rotated).reshape(shape),
    }


def history(v):
    hist, _ = replay.center._history(v["start"], v["duration"], v["ids"], v["pr"])
    end = v["start"] + v["duration"]
    for i, t in enumerate(v["start"]):
        prior = np.flatnonzero(end < t)
        ordered = prior[np.lexsort((v["ids"][prior], end[prior]))[::-1]][:32]
        if not np.array_equal(hist[i, hist[i] >= 0], ordered):
            raise ValueError("Invalid completion chronology")
    return hist


def evaluate(v):
    hist = history(v)
    raw = memory(v["x"], v["y"], hist, v["prior"])
    feat = memory(v["features"][:, :, :, :4], v["y"], hist, v["prior"])
    np.testing.assert_array_equal(raw["base"], feat["base"])
    original = feat["prob"]
    first = original[..., 0, :]
    direct = np.broadcast_to(raw["prob"][:, None, None], first.shape)
    base = np.broadcast_to(raw["base"][:, None, None], first.shape)
    extra = np.stack((direct, feat["damaged"][..., 0, :], base, first), axis=3)
    prob = np.concatenate((original, extra), axis=3)
    values = score.loss.score(prob, v["y"])
    delta = values[..., 1:, 0] - values[..., :1, 0]
    ci = score.loss.bootstrap(delta, v["start"])
    wins = (ci[..., 0] > 0) & (delta.mean(0) >= score.MARGIN)
    passes = wins[..., [ARMS.index(k) - 1 for k in REQUIRED]].all(-1)
    summary = {
        "means": values.mean(0),
        "difference": delta.mean(0),
        "interval": ci,
        "wins": wins,
        "passes": passes,
    }
    doc = {
        **{k: a.tolist() for k, a in summary.items()},
        "rows": len(hist),
        "count": int(passes.sum()),
        "changed": int((np.abs(first - extra[..., 1, :]).max(axis=-1) > 1e-7).sum()),
        "cases": int(first[..., 0].size),
    }
    return doc, {
        **summary,
        "ids": v["ids"],
        "history": hist,
        "forecasts": prob,
        "values": values,
        "base": raw["base"],
    }


def report():
    doc = {
        "run": 5757,
        "registration": REG,
        "names": score.BONES,
        "seeds": score.live.SEEDS,
        "flows": replay.FLOWS,
        "fee": score.loss.FEE,
        "margin": score.MARGIN,
        "arms": ARMS,
        "required": REQUIRED,
        "fields": score.loss.FIELDS,
        "sources": replay.SOURCES,
        "axes": {
            "values": "row model seed arm field",
            "difference": "other arm minus hidden loss",
        },
    }
    raw = {}
    for name in replay.FLOWS:
        doc[name], data = evaluate(inputs.load(name))
        raw.update({name + "_" + k: a for k, a in data.items()})
    doc["passed"] = all(doc[name]["count"] == 6 for name in replay.FLOWS)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
