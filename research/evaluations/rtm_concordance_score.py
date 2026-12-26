"""R5927. Selectively purchase causal checks and run the fresh targets separately."""

import numpy as np
import rtm_concordance_plan as plan

io = plan.io
pins = plan.pins
trial = plan.initial.trial
DEST = plan.data.prior.file(5927, "concordance-score")


def aggregate(v, a, events):
    r = plan.policy.evaluate(v, a, events)
    template = events["truth"][0]
    raw = v["score"][:, :, :, 64:]
    for key, values in (("raw", raw), ("calibrated", v["prob"] - 0.5)):
        hits = 0.5 + 0.5 * np.sign(values) * (2 * template.astype(float) - 1)
        r[key + "Hits"] = hits
        r[key + "Count"] = hits.sum(-1)
        r[key + "Gain"] = (hits - hits[:, 1:2]).clip(min=0).sum(-1)
        r[key + "Loss"] = (hits[:, 1:2] - hits).clip(min=0).sum(-1)
    # Role transfer is diagnostic. The two versions of a request are dependent.
    r["semanticCost"] = np.square(v["prob"] - template).mean(-1)
    n, votes = v["alignment"][:, 0], v["alignment"][:, 1]
    r["agreement"] = np.divide(
        votes, n, out=np.zeros_like(n, dtype=float), where=n != 0
    )
    r["pooledAgreement"] = np.divide(
        votes.sum(1), n.sum(1), out=np.zeros(2), where=n.sum(1) != 0
    )
    r["internalQualified"] = r["passes"][:, 1:6, :2].all((1, 2))
    r["revisionQualified"] = r["internalQualified"] & r["passes"][:, 6, :2].all(-1)
    return r


def report():
    v = io.load(plan.DEST, pins[5926])
    a = io.load(plan.initial.DEST, pins[5925])
    checked = plan.policy.prepare(v["prob"], a)
    for k, value in checked.items():
        np.testing.assert_array_equal(value, v[k])
    paid = trial.purchase(v["request"], plan.data, plan.initial.OBS)
    targets = trial.targets(plan.data, plan.initial.OBS)
    events = {**paid, **targets}
    raw = aggregate(v, a, events)
    return {
        "run": 5927,
        "registration": plan.data.REG,
        "plan": pins[5926],
        "observations": plan.initial.OBS,
        "models": plan.p.MODELS,
        "arms": plan.ARMS,
        "rules": plan.policy.RULES,
        "internal": bool(raw["internalQualified"].all()),
        "revision": bool(raw["revisionQualified"].all()),
        "alignment": bool((raw["pooledAgreement"] >= 0.9).all()),
        "axes": "tool=model,method,inspection,tool. Count,Gain,Loss and semanticCost=model,method,role. Gain and Loss relative to direct. agreement=model,role. probe log columns and target columns below.",
        "checks": trial.PROBE_COLUMNS,
        "targets": trial.TARGET_COLUMNS,
    }, {**raw, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
