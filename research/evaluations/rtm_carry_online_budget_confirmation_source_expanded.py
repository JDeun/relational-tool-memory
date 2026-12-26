"""R5651. Distill the broad training prior without changing stored recurrent states."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_offset as old
import rtm_carry_online_budget_confirmation_source_retune as heads

prev, source, check, trial = old.prev, old.source, old.check, old.trial
REG = old.REG
LOCK = "af2a7a099761daf3d43505ec25f944efd1bfb83e948395a156d98cbc9b84f9e1"
DEST = check.ROOT / "rtm-autoresearch-5651-confirmation-source-expanded.json"
RAW = DEST.with_suffix(".npz")
LEARN = ("hidden", "preMLP", "direct", "off", "counts")


def new_heads(v, counts, reference):
    # Use only teacher forecasts at observed rows and retain two exact controls.
    output = reference.copy()
    theta = []
    audits = []
    for i in range(3):
        targets = reference[i, source.ARMS.index("broad")].copy()
        targets[counts[i] == 0] = np.nan
        w, p, records = heads.fit_seed(v, i, counts[i], targets)
        ids = [heads.ARMS.index(k) for k in LEARN]
        theta.append(w[ids])
        audits.append(records)
        output[i, : len(LEARN)] = p[ids]
    return np.stack(theta), output, np.stack(audits)


def score_grid(laws, recent, p, fitted, actual, cost, original):
    panels = original.copy()
    diagnostic = np.empty((3, 4, 4, len(LEARN), 4))
    for i, a, b in np.ndindex(3, 4, 4):
        panel, info = source.front.evaluate(
            laws[a, b], recent[i], p[i, : len(LEARN)], fitted[i], actual[b], cost
        )
        panels[i, a, b, : len(LEARN)] = panel
        diagnostic[i, a, b] = info
    np.testing.assert_allclose(
        panels[..., 0, :], original[..., 0, :], atol=1e-12, rtol=0
    )
    return panels, diagnostic


def transfer(name, index, counts, inputs, frontier, draws, previous, cost):
    k = name + "_"
    record, v = heads.old.read(index)
    meta, weights = heads.old.comparison.read(index)
    heads.old.audit(record, v, meta, weights)
    np.testing.assert_array_equal(v["grid"], inputs["grid"])
    p = inputs[k + "predictions"][:, 1]
    baseline = inputs[k + "scores"][:, 1]
    rates = inputs["fitted"]
    recent = p[:, source.RESET]
    theta, predictions, replay = new_heads(v, counts, p[:, source.COLUMNS])
    estimates = old.compute(draws, recent, predictions, rates)
    panels, diagnostics = score_grid(
        inputs["laws"],
        recent,
        predictions,
        rates,
        inputs["actual"],
        cost,
        frontier[k + "scores"],
    )
    info, arrays = old.describe(estimates, panels, baseline, previous[k + "mean"])
    np.testing.assert_array_equal(
        arrays["index"][..., len(LEARN) :, :],
        previous[k + "index"][..., len(LEARN) :, :],
    )
    np.testing.assert_array_equal(
        arrays["scores"][..., len(LEARN) :, :, :],
        previous[k + "scores"][..., len(LEARN) :, :, :],
    )
    recovery = float(np.max(abs(replay[:, 0] - replay[:, 3])))
    if not recovery <= 1e-8:
        raise ValueError("Forecast not restored")
    info.update(
        recovery=recovery,
        changed=abs(replay[:, 0] - replay[:, 1]).max(1).tolist(),
        optimalSaving=diagnostics[..., 3].mean((1, 2)).tolist(),
    )
    arrays.update(
        theta=theta,
        predictions=predictions,
        replay=replay,
        diagnostics=diagnostics,
        frontier=panels,
    )
    return info, arrays


def report():
    old.verify()
    prev.verify(old.DEST, LOCK)
    prev.verify(heads.DEST, trial.old.LOCK)
    if source.ARMS[: len(LEARN)] != LEARN:
        raise ValueError("Check layout")
    doc = old.manifest(5651, LOCK)
    doc.update(learned=LEARN, replay=heads.REPLAY, penalty=heads.readout.PENALTY)
    doc["axes"].update(
        theta="seed learnedArm coefficient",
        predictions="seed arm row",
        replay="seed event id",
        diagnostics="seed family rate learnedArm (A,B,optimum,saving)",
        frontier="seed family rate arm strength field",
        optimalSaving="seed learnedArm",
    )
    with np.load(heads.RAW) as f:
        counts = f["counts"]
        np.testing.assert_array_equal(counts.sum(1), np.full(3, 3072))
    raw = {"trainingCounts": counts}
    doc["axes"]["trainingCounts"] = "seed row"
    with (
        np.load(trial.RAW) as base,
        np.load(source.RAW) as panel,
        np.load(old.old.RAW) as hist,
        np.load(old.RAW) as previous,
    ):
        draws = hist["draws"]
        for i, name in enumerate(check.MODELS):
            doc[name], arrays = transfer(
                name, i, counts, base, panel, draws, previous, doc["cost"]
            )
            raw.update({name + "_" + k: v for k, v in arrays.items()})
    for key in ("transfer", "unique", "improved", "broadTransfer"):
        doc[key] = all(doc[n][key] for n in check.MODELS)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(*report(), DEST, (*old.KEYS, "learned", "replay"))
