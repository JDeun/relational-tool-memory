"""R5765. Held-out CI comparisons including same-type frequency."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance as cv
import rtm_carry_online_budget_confirmation_source_covariance_metrics as metrics

score = metrics.score
ARMS = (*metrics.ARMS, "sameType")
REQUIRED = (*metrics.REQUIRED, "sameType")
FIELDS = metrics.FIELDS


def evaluate(v, logits, inputs, prior):
    n = len(v["start"])
    prior = np.asarray(prior, dtype=np.float64)
    if prior.shape != (3,) or not (prior > 0).all() or abs(prior.sum() - 1) > 1e-12:
        raise ValueError("Invalid prior")
    if not n:
        return {
            "arms": list(ARMS),
            "rows": 0,
            "hours": 0,
            "empty": True,
            "eligible": False,
            "count": 0,
            "passed": False,
        }, {"ids": v["ids"]}
    recent = v["recent"]
    if (
        recent.shape != (n, 4)
        or recent.dtype.kind not in "iu"
        or ((recent < 0) | (recent > 2)).any()
    ):
        raise ValueError("Expected four recent class IDs")
    hist = cv.history(v)
    state = cv.memory(v["x"].reshape(n, 16), v["y"], hist, prior)
    for key in ("query", "rotated", "relation", "restored", "base"):
        expected = state["relation" if key == "restored" else key]
        np.testing.assert_allclose(inputs[key], expected, rtol=0, atol=1e-14)
    # R5761 reads only the recent arm of this legacy input.
    four = (np.eye(3)[recent].sum(1) + 1) / 7
    probs = np.broadcast_to(four[:, None, None, None], (n, 2, 3, len(score.ARMS), 3))
    doc, data = metrics.evaluate(
        {**v, "base": state["base"], "probs": probs}, logits, state["prob"]
    )
    same = (hist >= 0) & (v["pr"][hist] == v["pr"][:, None])
    counts = same.sum(1)
    hits = (np.eye(3)[v["y"]][hist] * same[..., None]).sum(1)
    matched = (hits + 4 * prior) / (counts[:, None] + 4)
    matched[counts == 0] = state["base"][counts == 0]
    p = np.broadcast_to(matched[:, None, None], (n, 2, 3, 3))
    values = score.loss.score(p, v["y"])
    actions = score.loss.actions(p)
    delta = values[..., 0] - data["values"][..., 0, 0]
    ci = score.loss.bootstrap(delta, v["start"], draws=metrics.DRAWS, seed=metrics.SEED)
    win = (delta.mean(0) >= score.MARGIN) & (ci[..., 0] > 0)
    eligible = n >= 100 and doc["hours"] >= 12
    hidden = data["forecasts"][..., 0, :]
    changed = (actions != data["actions"][..., 0]).sum(0)
    data.update(history=hist, sameTypeCounts=counts)
    for key, extra in (
        ("forecasts", p),
        ("values", values),
        ("means", values.mean(0)),
        ("interval", ci),
    ):
        data[key] = np.concatenate((data[key], extra[..., None, :]), axis=-2)
    for key, extra in (
        ("actions", actions),
        ("difference", delta.mean(0)),
        ("wins", win),
        ("maxChange", np.abs(p - hidden).max(axis=(0, 3))),
        ("changedActions", changed),
    ):
        data[key] = np.concatenate((data[key], extra[..., None]), axis=-1)
    data["comparisonPasses"] &= win
    data["passes"] &= win & eligible
    data["noRoom"] |= values[..., 0].mean(0) < score.MARGIN
    data["averageLoss"] = data["means"][..., 0].mean(axis=(0, 1))
    doc.update(
        arms=list(ARMS),
        required=list(REQUIRED),
        eligible=eligible,
        sameTypeFallbacks=int((counts == 0).sum()),
        originalCount=doc["count"],
        averageLoss=data["averageLoss"].tolist(),
        count=int(data["passes"].sum()),
        passed=bool(data["passes"].all()),
    )
    for key in doc.keys() & data.keys():
        doc[key] = data[key].tolist()
    return doc, data
