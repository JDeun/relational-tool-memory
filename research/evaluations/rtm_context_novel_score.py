"""Score the independent 12-tool block using the previously frozen checks and probabilities."""

import numpy as np
import rtm_context_novel_plan as frozen

data, gate, io = frozen.data, frozen.gate, frozen.io
source = gate.source
trial = source.trial
PRED = "7d60e4010f582584f7d27f93e1ccfbc936115f32da6a3a6341885cfdef7de21e"
OLD = "64e2c4362a25a13f3b562c59a4ab6bddabf3d16eb4b58707eca4e58e7cf00433"
DEST = frozen.plan.file(5852, "score")


def compare(cost, prob, y):
    # A weighted cost for each individual question, then aggregate by tool.
    blended = 0.75 * cost[:, 0] + 0.25 * cost[:, 1]
    all_cost = np.concatenate([cost, blended[:, None]], axis=1)
    all_prob = np.concatenate(
        [prob, (0.75 * prob[:, 0] + 0.25 * prob[:, 1])[:, None]], axis=1
    )
    shape = all_cost.shape[:-1]
    metrics = []
    for r, j, i in np.ndindex(shape[:3]):
        stats = source.stats.metrics(all_prob[r, j, i], y, all_cost[r, j, i])
        metrics.append({k: stats[k] for k in ("post", "delta", "se", "passes", "sign")})
    output = {k: np.stack([m[k] for m in metrics]).reshape(shape) for k in metrics[0]}
    # The weighted pre-check loss must blend the two squared errors, not square a blended forecast.
    pre = ((prob - y) ** 2).mean(-1)
    output["pre"] = np.concatenate(
        [pre, (0.75 * pre[:, 0] + 0.25 * pre[:, 1])[:, None]], axis=1
    )
    output["toolCost"] = all_cost.reshape(*shape, 12, 4).mean(-1)
    output["safe"] = (output["delta"][:, :2, :, gate.BASE] >= -0.005).all(1)
    output["unique"] = output["passes"][:, 2, :, 1:].all(-1)
    output["adopt"] = output["safe"] & output["unique"]
    return output


def report():
    raw = io.load(frozen.DEST, PRED)
    mask = raw["mask"][:, :2]
    prob = raw["forecast"][:, :2]
    if prob.shape != (4, 2, 2, len(gate.ARMS), 48):
        raise ValueError("Unexpected plan")
    np.testing.assert_array_equal(mask, np.argsort(raw["ranking"][:, :2], axis=-1) < 12)
    for key in ("mask", "forecast", "ranking"):
        np.testing.assert_array_equal(raw[key][:, 0], raw[key][:, 2])
    versions = trial.cases(data.novel, data.DEST, OLD)
    reply, checks = trial.purchase(versions, mask, data.novel)
    truth, targets = trial.targets(versions, data.novel)
    cost, updated = trial.score(prob, mask, reply, truth)
    out = compare(cost, prob, truth)
    out.update(
        {
            "truth": truth,
            "checks": checks,
            "targets": targets,
            "reply": reply,
            "cost": cost,
            "updated": updated,
            "changedChecks": (mask != mask[..., gate.BASE : gate.BASE + 1, :]).sum(-1)
            // 2,
        }
    )
    summary = {}
    for i, name in enumerate(frozen.plan.MODELS):
        table = out["post"][0, :, i]
        best = int(table[2, 1:].argmin() + 1)
        summary[name] = {
            "selected": raw["selected"][i, 0].tolist(),
            "rtm": table[:, 0].tolist(),
            "base": table[:, gate.BASE].tolist(),
            "noWrite": table[:, 1].tolist(),
            "bestControl": gate.ARMS[best],
            "bestCost": float(table[2, best]),
            "swaps": out["changedChecks"][0, :, i, 0].tolist(),
            "safe": bool(out["safe"][0, i]),
            "unique": bool(out["unique"][0, i]),
            "adopt": bool(out["adopt"][0, i]),
        }
    meta = {
        "registration": gate.REG,
        "run": 5852,
        "plan": PRED,
        "observations": OLD,
        "arms": gate.ARMS,
        "models": frozen.plan.MODELS,
        "tools": data.novel.NAMES,
        "rules": frozen.RULES,
        "summary": summary,
        "adopt": bool(out["adopt"][0].all()),
        "axes": "per observation: rule,state [clean,swapped],model,arm,question. Summary arrays pre/post/delta/se/sign add a third state, 75% clean plus 25% swapped. delta=control minus RTM. Checks and targets as R5847.",
    }
    return meta, out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
