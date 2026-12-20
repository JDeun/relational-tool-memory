"""R5907. Paired direction diagnostics under identical observation limits."""

import numpy as np
import rtm_direction_plan as plan
import rtm_identifier_metrics as metrics
import rtm_identifier_trial as trial
import rtm_prefix_signal as signal
import rtm_retrieval_nonlinear_score as previous
import rtm_retrieval_oracle as oracle

io = plan.io
pins = plan.pins
base = plan.base
DEST = base.data.prior.file(5907, "direction-score")


def check(v):
    if (
        v["prob"].shape != (2, 8, 2, 48)
        or v["mask"].shape != (2, 2, 8, 2, 48)
        or v["mask"].dtype != bool
    ):
        raise ValueError("Expected two backbones and eight readouts")
    common = np.random.default_rng(586303).permutation(48) < 12
    np.testing.assert_array_equal(
        v["mask"][:, 1], np.broadcast_to(common, v["prob"].shape)
    )
    for i in range(2):
        np.testing.assert_array_equal(
            v["mask"][i, 0], plan.p.inspect.plan(v["prob"][i])["mask"]
        )
        np.testing.assert_allclose(
            v["prob"][i, :, 0], 1 - v["prob"][i, :, 1], rtol=0, atol=1e-15
        )


def aggregate(v, events):
    check(v)
    mask = v["mask"]
    truth = events["truth"]
    y = truth[0, 0]
    np.testing.assert_array_equal(truth[0], 1 - truth[1])
    np.testing.assert_array_equal(truth[:, 0], 1 - truth[:, 1])
    reply = events["reply"].reshape(*mask.shape[:-1], 2, 48)
    rows = []
    for i, j in np.ndindex(2, 2):
        prob = v["prob"][i]
        m = mask[i, j]
        metrics_row = metrics.metrics(prob, m, reply[i, j], truth)
        errors = (prob - truth[:, 0]) ** 2
        cost = np.where(m, errors + 0.04, 0.1875 + 0.25 * errors)
        tool = cost.reshape(8, 2, 12, 4).mean((1, 3))
        np.testing.assert_allclose(metrics_row["tool"], tool, atol=1e-12, rtol=0)
        rows.append(metrics_row)
    raw = {
        k: np.stack([r[k] for r in rows]).reshape(2, 2, *rows[0][k].shape)
        for k in ("before", "post", "tool", "delta", "se", "sign", "passes")
    }
    raw["qualified"] = raw["passes"][:, 0, 1:].all(-1)
    raw["count"] = mask.sum(-1)
    sign = 2 * y.astype(float) - 1
    score = v["score"][:, :, 64:]
    prob = v["prob"][:, :, 0]
    raw["scoreHits"] = signal.align(score, sign)
    raw["probHits"] = signal.align(prob - 0.5, sign)
    raw["meanAbsShift"] = np.abs(prob - prob[:, 1:2]).mean(-1)
    raw["changed"] = np.stack(
        [
            np.stack(
                [
                    ((x[:, 1:2] * sign < 0) & (x * sign > 0)).sum(-1),
                    ((x[:, 1:2] * sign > 0) & (x * sign < 0)).sum(-1),
                ],
                axis=-1,
            )
            for x in (score, prob - 0.5)
        ],
        axis=1,
    )
    results = [oracle.limits(prob[i, :3], y, mask[i, 0, 1, 0]) for i in range(2)]
    raw.update({"oracle_" + k: np.stack([r[k] for r in results]) for k in results[0]})
    np.testing.assert_allclose(
        raw["oracle_cost"][:, 0, 0], raw["post"][:, 0, 1], atol=1e-12, rtol=0
    )
    return raw


def report():
    v = io.load(plan.DEST, pins[5906])
    check(v)
    events = trial.execute(
        v["mask"].reshape(-1, 2, 48), source=base.data, digest=base.OBS
    )
    raw = aggregate(v, events)
    original = io.load(previous.primary.DEST, pins[5891])
    nonlinear = io.load(previous.DEST, pins[5894])
    for k in ("truth", "targets"):
        np.testing.assert_array_equal(original[k], events[k])
    np.testing.assert_array_equal(
        raw["tool"][:, :, [1, 3, 4, 5]], original["tool"][:, :, [1, 3, 4, 0]]
    )
    np.testing.assert_array_equal(raw["tool"][:, :, 6], nonlinear["tool"][:, :, 1])
    return {
        "run": 5907,
        "registration": plan.data.REG,
        "plan": pins[5906],
        "observations": base.OBS,
        "models": plan.p.MODELS,
        "arms": plan.ARMS,
        "rules": plan.p.RULES,
        "candidate": bool(raw["qualified"].all()),
        "axes": "post model,policy,arm. changed model,raw or calibrated,arm,corrected or damaged vs direct. meanAbsShift calibrated vs direct. oracle_gain model,fixed or hindsight inspections,direct or plus write or plus swapped. Reused tools for mechanism only.",
    }, {**raw, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
