"""R5857. Price the purchased mapping observations and independent actual target executions."""

import numpy as np
import rtm_identifier_metrics as stats
import rtm_identifier_plan as frozen
import rtm_identifier_trial as trial

pred = frozen.pred
io = frozen.io
LOCK = "71d15362b92998a3f947dad0645a41280d710f5da81082db19794bac94ad7489"
DEST = frozen.data.file(5857, "score")
RULES = ("benefit", "uncertain")
Q = 0.25
PRICE = 0.04


def audit(out, prob, mask, truth, q=Q, price=PRICE):
    # For a fixed operation y, the uninspected error marginalized over flips
    # is q(1-q)+(1-2q)^2 (p-y)^2. A confirmed mapping leaves (p-y)^2.
    np.testing.assert_array_equal(truth[0, 0], truth[1, 1])
    np.testing.assert_array_equal(truth[1, 0], 1 - truth[0, 0])
    np.testing.assert_array_equal(truth[:, 0], 1 - truth[:, 1])
    actual = truth[:, 0]
    error = (prob - actual) ** 2
    expected = q * (1 - q) + (1 - 2 * q) ** 2 * error
    blind = pred.ARMS.index("blind")
    expected[blind] = error[blind]
    np.testing.assert_allclose(out["before"], expected.mean((1, 2)), atol=1e-12, rtol=0)
    after = np.where(mask, error + price, expected)
    np.testing.assert_allclose(out["post"], after.mean((1, 2)), atol=1e-12, rtol=0)
    for k in ("noWrite", "neutral", "blind"):
        i = pred.ARMS.index(k)
        target = 0.25 + np.mean((prob[i] - 0.5) ** 2)
        np.testing.assert_allclose(out["before"][i], target, atol=1e-12, rtol=0)
        if mask[i].any():
            raise AssertionError("Uninformed policy acquired a reply")


def evaluate(plan, events):
    mask = np.stack((plan["mask"], plan["uncertain"]))
    replies = events["reply"].reshape(*mask.shape[:-1], 2, 48)
    entries = []
    for k, i in np.ndindex(mask.shape[:2]):
        p = plan["prob"][i]
        m = mask[k, i]
        s = stats.metrics(
            p, m, replies[k, i], events["truth"], pre_override=plan["pre"][i]
        )
        audit(s, p, m, events["truth"])
        for flip, key in enumerate(("restored", "rewritten")):
            # Compare purchased rows to the actual cached states of the corrected memory.
            np.testing.assert_allclose(
                s["updated"][:, :, flip][m], plan[key][i][m], rtol=0, atol=1e-12
            )
        entries.append(s)
    result = {
        k: np.stack([v[k] for v in entries]).reshape(
            *mask.shape[:2], *entries[0][k].shape
        )
        for k in entries[0]
    }
    result["count"] = mask.sum(-1)
    result["saving"] = result["before"] - result["post"]
    result["expectedSaving"] = (mask * (plan["gain"] - PRICE)).sum(-1).mean(-1) / 48
    result["advantage"] = result["post"][1] - result["post"][0]
    result["semantic"] = ((plan["prob"] - events["truth"][:, 0]) ** 2).mean((-1, -2))
    names = [pred.ARMS.index(k) for k in pred.DIRECT]
    result["adopt"] = result["passes"][0][:, names].all(-1)
    return result


def report():
    plan = io.load(frozen.DEST, LOCK)
    masks = np.stack([plan["mask"], plan["uncertain"]])
    for i, p in enumerate(plan["prob"]):
        values = pred.schedules(p)
        for k, v in values.items():
            np.testing.assert_array_equal(plan[k][i], v)
    events = trial.execute(masks.reshape(-1, 2, 48))
    s = evaluate(plan, events)
    summary = {}
    for i, name in enumerate(frozen.MODELS):
        costs = s["post"][0, i]
        best = min(pred.DIRECT, key=lambda k: costs[pred.ARMS.index(k)])
        summary[name] = {
            "before": float(s["before"][0, i, 0]),
            "post": float(costs[0]),
            "bestDirect": best,
            "bestCost": float(costs[pred.ARMS.index(best)]),
            "rtmChecks": int(s["count"][0, i, 0, 0]),
            "adopt": bool(s["adopt"][i]),
        }
    return (
        {
            "registration": frozen.data.REG,
            "run": 5857,
            "plan": LOCK,
            "observations": trial.OLD,
            "models": frozen.MODELS,
            "arms": pred.ARMS,
            "direct": pred.DIRECT,
            "rules": RULES,
            "summary": summary,
            "adopt": bool(s["adopt"].all()),
            "checks": trial.CHECK_COLUMNS,
            "targets": trial.TARGET_COLUMNS,
            "tools": frozen.data.native.NAMES,
            "axes": "method index in checks flattens rule,model,arm. event order then observed direction, hidden flip, item. Marginal means average observed directions and weight flips by 0.25. tool ends in 12 tool blocks.",
        },
        {**s, **events},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
