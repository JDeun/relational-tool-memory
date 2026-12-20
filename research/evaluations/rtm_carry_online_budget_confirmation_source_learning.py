"""R5657. Recompute frozen controls and evaluate the effect of writer updates."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_adjusted as old
import rtm_carry_online_budget_confirmation_source_writer_audit as audit
import rtm_carry_online_budget_confirmation_source_writer_score as score

base, check, source, prev = old.base, old.check, old.source, old.prev
layout = base.old.heads.old
REG = "84290110a6a0e5e1e436d98aed79ecfdd1ac8a7d"
LOCK = "eef7fce2cfec4e74a7df3ece2c5af113419d763f87c231ec4f74a439193071ab"
RUNS = (
    "980a273012a860471519be770f241b876626f75df31d2f6030a584c5aa3878f2",
    "fe15fccfeef8cfe11359c0ffe667d5df1599143afbde27e16ab935993ac3c687",
)
COST = "018ce0d7f8d19e2fdc828cfb187c292918ab3c99f9789ce4e23b92a2d876b7b3"
DEST = check.ROOT / "rtm-autoresearch-5657-confirmation-source-learning.json"
RAW = DEST.with_suffix(".npz")
BENCH = check.ROOT / "rtm-autoresearch-5657-confirmation-source-writer-cost.json"


def read(i):
    name = check.MODELS[i]
    path = (
        check.ROOT
        / f"rtm-autoresearch-{5655 + i}-confirmation-source-writer-{name}.json"
    )
    prev.verify(path, RUNS[i])
    doc = json.loads(path.read_text())
    if (
        doc["run"] != 5655 + i
        or doc["registration"] != REG
        or doc["backbone"] != name
        or doc["lengths"] != [32, 8, 8]
    ):
        raise ValueError("Wrong live run")
    with np.load(path.with_suffix(".npz")) as f:
        values = {k: f[k] for k in f.files}
    for k in ("sources", "registration", "run", "lengths", "fields"):
        np.testing.assert_array_equal(values[k], doc[k])
    if str(values["name"]) != name:
        raise ValueError("Swapped model")
    np.testing.assert_array_equal(values["names"], layout.score.ARMS)
    np.testing.assert_array_equal(
        values["grid"], np.indices((33, 9, 9)).reshape(3, -1).T
    )
    return doc, values


def errors(teacher, counts, previous, before, pred):
    # A training diagnostic only. The loss is computed on observed rows.
    if counts.shape != teacher.shape or not (
        (counts >= 0).all() and (counts.sum(1) == 3072).all()
    ):
        raise ValueError("Wrong training multiplicities")

    def logit(p):
        if not ((p > 0) & (p < 1)).all():
            raise ValueError("Non-interior training forecast")
        return np.log(p) - np.log1p(-p)

    inputs = np.stack(
        [previous[:, :4], before[:, :4, :, 0], pred[:, :4, :, 0]], axis=-1
    )
    result = []
    for s, n in enumerate(counts):
        use = n > 0
        target = logit(teacher[s, use])
        logits = logit(inputs[s][:, use, :])
        result.append(
            np.average((logits - target[None, :, None]) ** 2, axis=1, weights=n[use])
        )
    return np.stack(result)


def validate_sources():
    for path, sha in (
        (old.DEST, LOCK),
        (old.old.DEST, old.LOCK),
        (base.DEST, old.old.LOCK),
        (base.old.DEST, base.LOCK),
        (base.trial.DEST, source.LOCK),
        (base.old.heads.DEST, base.trial.old.LOCK),
    ):
        prev.verify(path, sha)
    if check.sha(BENCH) != COST or json.loads(BENCH.read_text())["registration"] != REG:
        raise ValueError("Timing record changed")


def analyze(i, inputs, hist, baseline, expanded, origin, price):
    name = check.MODELS[i]
    doc, v = read(i)
    meta, w = layout.comparison.read(i)
    start, prior = layout.read(i)
    layout.audit(start, prior, meta, w)
    counts = expanded["trainingCounts"]
    targets = expanded[name + "_predictions"][:, -1]
    expected = [
        meta["raw"],
        start["raw"],
        check.sha(base.old.heads.RAW),
        check.sha(base.old.RAW),
    ]
    if doc["sources"] != expected:
        raise ValueError("Training input hashes changed")
    audit_result = audit.verify(doc, v, meta, w, counts, targets)
    previous = expanded[name + "_predictions"]
    prediction = layout.forecasts(v)
    before = np.stack([v[f"before_{j}"] for j in range(3)])
    train = errors(targets, counts, previous, before, prediction)
    old_states = np.stack([prior[f"states_{j}"][:4] for j in range(3)])
    new_states = np.stack([v[f"states_{j}"][:4] for j in range(3)])
    drift = np.sqrt(np.mean((new_states - old_states) ** 2, axis=(2, 3)))
    timing = []
    for j in range(3):
        diff = []
        for k, arm in enumerate(layout.score.ARMS[:4]):
            change = (new_states[j, k] - old_states[j, k]) @ w[f"param_{j}_{arm}_3"][
                :, 1:
            ]
            diff.append(
                float(np.sqrt(np.average((change**2).mean(1), weights=counts[j])))
            )
        timing.append(diff)
    d, r = score.evaluate(
        inputs["laws"],
        baseline["pairs"],
        hist["estimates"][..., 2, :],
        inputs["actual"],
        price,
        origin[name + "_predictions"][:, 1, source.RESET],
        previous,
        prediction,
        hist["scores"][..., 2, :],
        baseline[name + "_scores"],
    )
    d.update(
        audit=audit_result,
        trainError=train.tolist(),
        stateDrift=drift.tolist(),
        timingDrift=timing,
        seconds=np.asarray(doc["seconds"]).mean(0).tolist(),
    )
    r.update(
        trainError=train,
        stateDrift=drift,
        timingDrift=timing,
        order=np.stack([v[f"order_{j}"] for j in range(3)]),
    )
    return d, r


def report():
    validate_sources()
    template = json.loads(old.DEST.read_text())
    doc = {
        k: template[k]
        for k in (
            "cost",
            "archiveCost",
            "priors",
            "families",
            "rates",
            "fields",
            "arms",
            "gates",
            "fit",
            "axes",
        )
    }
    doc.update(run=5657, registration=REG, source=LOCK, runs=RUNS, directCost=COST)
    doc["axes"].update(
        pairs="from R5654",
        vsOriginal="R5654 minus R5657, prevalence candidate loss, NPZ additionally seed repeat",
        paired="prevalence seed repeat",
        pairedCounts="prevalence seed",
        seedDelta="prevalence seed loss",
        seedImproved="prevalence seed",
        trainError="seed firstFourArms (old, after Adam, refit) mean squared logit error",
        stateDrift="seed firstFourArms RMS over grid and dimensions",
        timingDrift="seed firstFourArms RMS on training examples",
        seconds="arm (training, catalog, refit) seconds per seed",
        order="seed step batch",
    )
    raw = {}
    with (
        np.load(base.RAW) as inputs,
        np.load(old.old.RAW) as hist,
        np.load(old.RAW) as baseline,
        np.load(base.old.RAW) as expanded,
        np.load(base.trial.RAW) as origin,
    ):
        np.testing.assert_array_equal(expanded["arms"], source.ARMS)
        np.testing.assert_array_equal(hist["actual"], inputs["actual"])
        for i, name in enumerate(check.MODELS):
            doc[name], r = analyze(
                i, inputs, hist, baseline, expanded, origin, doc["cost"]
            )
            raw.update({name + "_" + k: v for k, v in r.items()})
    np.testing.assert_array_equal(raw["qwen_order"], raw["gemma_order"])
    for k in ("transfer", "unique", "improved"):
        doc[k] = all(doc[n][k] for n in check.MODELS)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "priors",
            "arms",
            "rates",
            "families",
            "fields",
            "fit",
            "gates",
        ),
    )
