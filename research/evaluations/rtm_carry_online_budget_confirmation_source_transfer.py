"""R5635. Unseen change times, two reversals and an expanded direct control."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_audit as comparison
import rtm_carry_online_budget_confirmation_source_unseen as unseen

check = comparison.check
policy = check.policy
REG = "67f4738cf09b5c830e004265c46d23db310fc00f"
DEST = check.ROOT / "rtm-autoresearch-5635-confirmation-source-transfer.json"
RAW = DEST.with_suffix(".npz")
ARMS = (*check.ARMS, "robust")
METHODS = ("original", "distilled")
FIELDS = (
    "current",
    "selectedWithCost",
    "probeMass",
    "selected",
    "randomWithCost",
    "alwaysWithCost",
)
GATES = ("memory", "unique")


def score(joint, p, fitted, actual, cost):
    """Compute loss conditional on each path without disclosing the path to the policy."""
    p = np.asarray(p, float)
    if (
        joint.shape != (len(p), 5, 2)
        or not (np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all())
        or not (joint >= 0).all()
        or not np.isclose(joint.sum(), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Incomplete probability law")
    trace = policy._trace(p, fitted, cost)
    weight = joint.sum((0, 2))
    joint = joint / weight[None, :, None]
    yes = trace[:, 1]
    rate = yes @ joint.sum(-1)
    y = np.arange(2)
    before = (p[:, None] - y) ** 2
    # A further check depends on current class, not change time.
    after = (trace[:, 2, None] - y) ** 2 * (1 - actual) + (
        trace[:, 3, None] - y
    ) ** 2 * actual

    def reduce(x):
        return (joint * x[:, None, :]).sum((0, 2))

    risk, always = reduce(before), reduce(after)
    selected = reduce(np.where(yes[:, None] > 0, after, before))
    # One random frequency overall, independent of hidden path.
    overall = rate @ weight
    random = (1 - overall) * risk + overall * (always + cost)
    by = np.stack(
        (risk, selected + rate * cost, rate, selected, random, always + cost), -1
    )
    return np.vstack([weight @ by, by]), trace


def qualify(scores):
    base = scores[:, 0, 0, :2]
    wins = (base[:, None, :] < scores[:, :, 0, :2]).all(-1)
    memory = wins[:, [ARMS.index(k) for k in ("reset", "off")]].all(-1)
    unique = memory & wins[
        :, [ARMS.index(k) for k in ("direct", "preMLP", "fitted", "robust")]
    ].all(-1)
    return np.stack((memory, unique), -1)


def evaluate(values, data, joint, floor):
    scores = []
    traces = []
    for i in range(3):
        fitted, direct = policy.controls(data, i)
        strong = unseen.robust(data["grid"], fitted)
        predictions = [*values[f"predictions_{i}"][:, :, 0], direct[:, 0], strong]
        rows, checks = zip(
            *(
                score(joint, p, fitted, data["q"], float(data["cost"]))
                for p in predictions
            ),
            strict=True,
        )
        scores.append(np.stack(rows))
        traces.append(np.stack(checks))
    scores = np.stack(scores)
    if not (scores[:, :, 0, :2] + 1e-12 >= floor[0, :2]).all():
        raise ArithmeticError("Loss below information floor")
    flags = qualify(scores)
    avg = scores.mean(0)
    return (
        {
            "means": dict(zip(ARMS, avg.tolist(), strict=True)),
            "counts": dict(zip(GATES, flags.sum(0).tolist(), strict=True)),
            "memory": bool(flags[:, 0].all()),
            "pass": bool(flags[:, 1].all()),
        },
        scores,
        flags,
        np.stack(traces),
    )


def report():
    src, data = check.load(0)
    grid, q = data["grid"], data["q"]
    known = unseen.distribution(grid, q, [(), (16,), (32,)], [0.5, 0.25, 0.25])
    np.testing.assert_allclose(known, data["joint"], rtol=1e-12, atol=0)
    joint = unseen.distribution(grid, q, unseen.TEST, unseen.PRIOR)
    p = joint[:, :, 1].sum(1) / joint.sum((1, 2))
    oracle, trace = score(joint, p, q, q, float(data["cost"]))
    doc = {
        "run": 5635,
        "registration": REG,
        "source": [*check.LOCKS, *comparison.LOCKS],
        "methods": METHODS,
        "arms": ARMS,
        "gates": GATES,
        "fields": FIELDS,
        "oracle": oracle.tolist(),
        "paths": ["mean", *unseen.TEST],
        "prior": unseen.PRIOR.tolist(),
        "trace": policy.TRACE_FIELDS,
        "axes": {
            "scores": "seed arm path field",
            "means": "arm path field",
            "traces": "seed arm grid traceField",
            "joint": "grid path current excluding mean",
            "gates": "seed gate, primary applies to distilled only",
        },
    }
    raw = {"oracle": trace, "grid": grid, "joint": joint}
    for j, name in enumerate(check.MODELS):
        doc[name] = {}
        for method, (record, values) in zip(
            METHODS, (check.load(j + 1), comparison.read(j)), strict=True
        ):
            check.audit(record, src["raw"], values)
            np.testing.assert_array_equal(values["grid"], grid)
            summary, scores, flags, traces = evaluate(values, data, joint, oracle)
            doc[name][method] = summary
            for field, x in (("scores", scores), ("flags", flags), ("traces", traces)):
                raw[f"{name}_{method}_{field}"] = x
    for method in METHODS:
        np.testing.assert_allclose(
            raw[f"qwen_{method}_scores"][:, -2:],
            raw[f"gemma_{method}_scores"][:, -2:],
            rtol=0,
            atol=1e-12,
        )
    for key in ("memory", "pass"):
        doc[key] = all(doc[n]["distilled"][key] for n in check.MODELS)
    return doc, raw


def save(doc, raw):
    arrays = {
        "run": 5635,
        "registration": REG,
        "arms": ARMS,
        "fields": FIELDS,
        "traceFields": policy.TRACE_FIELDS,
        **raw,
    }
    if not RAW.exists():
        with RAW.open("xb") as fp:
            np.savez_compressed(fp, **arrays)
    with np.load(RAW) as f:
        if set(f.files) != set(arrays):
            raise ValueError("Missing transfer results")
        for k, v in arrays.items():
            np.testing.assert_array_equal(f[k], v)
    doc["raw"] = check.sha(RAW)
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    if data != DEST.read_text():
        raise ValueError("Replay mismatch")
    print(check.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
