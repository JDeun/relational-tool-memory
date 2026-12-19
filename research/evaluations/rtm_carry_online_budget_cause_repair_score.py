"""R5267. Compare current-only and complete cause repair at the actual refresh time."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_cause_repair as run
import rtm_carry_online_budget_variance_increment as inc
import rtm_carry_online_budget_wait_trial as archive
import torch

f = inc.f
METRICS = (
    "rawGain",
    "wrongGain",
    "correctVsWrong",
    "currentVsWrong",
    "bothVsWrong",
    "currentVsBoth",
    "changed",
    "lateChanged",
    "lateResidual",
    "earlyLoss",
    "refreshMass",
)
MODELS = (0, 2)


def join(indices, restored, wrong):
    # First axis of each signal table is training order. Keep the reads separate even
    # when the same feature row appears as both an original and a refresh.
    assert restored.shape == wrong.shape and restored.shape[-1] == 2
    assert indices.min() >= 0 and indices.max() < restored.shape[-2]
    pairs = ((wrong, wrong), (wrong, restored), (restored, restored))
    joined = np.stack([np.concatenate(pair, axis=-2) for pair in pairs])
    clock = indices.copy()
    clock[1] += restored.shape[-2]
    return clock, joined


def repair(late, original, wrong, partial, fixed):
    # Predictions already emitted cannot be altered by a later correction.
    assert np.max(abs(original - fixed)) <= 1e-12
    assert np.max(abs(np.where(late, 0, wrong - partial))) <= 1e-12
    both = np.where(late, fixed, wrong)
    assert np.max(abs(np.where(late, original - both, 0))) <= 1e-12
    return both


def measures(y, one, original, wrong, partial, fixed, middle, late):
    both = repair(late, original, wrong, partial, fixed)
    assert not np.where(middle | late, 0, original - wrong).any()

    def gain(a, b):
        return (y - b) ** 2 - (y - a) ** 2

    gap = gain(original, wrong)
    saved = gain(both, wrong)
    early = np.where(middle, gap, 0)
    np.testing.assert_allclose(gap, early + saved, atol=1e-12, rtol=0)
    changed = abs(original - wrong) > 1e-12
    residual = abs(both - partial) > 1e-12
    return np.stack(
        [
            gain(original, one),
            gain(wrong, one),
            gap,
            gain(partial, wrong),
            saved,
            gain(partial, both),
            changed,
            changed & late,
            residual & late,
            early,
            np.broadcast_to(late, gap.shape),
        ],
        axis=1,
    )


def changes(*args):
    with (
        patch.object(f, "LEARNED", run.KINDS),
        patch.object(f, "METHODS", (*run.KINDS, "first", "F", "odds")),
    ):
        yield from f.changes(*args)


def panel(i, doc, y, values, result):
    prob, _ = f.inputs(i, doc)
    weights = f.coefficients(i)
    middle, late = inc.phases(doc["steps"])
    output = {}
    errors = []
    for t, schedule in enumerate(f.SCHEDULES):
        one = doc["one"][t]
        baseline = np.stack(
            [step[:, :2] for step in changes(doc, t, prob[t], values, weights)]
        )
        for j, a in enumerate(MODELS):
            arm = f.CANDIDATES[a]
            np.testing.assert_allclose(
                result[0, j], doc["signals"][a, :, :2], atol=1e-8, rtol=0
            )
            coeff = {
                (b, name): weights[a, name] for b in range(3) for name in run.KINDS
            }
            for r in (1, 2):
                clock, joined = join(doc["indices"], result[0, j], result[r, j])
                mutated = {**doc, "indices": clock, "signals": joined}
                stats = np.zeros((2, len(METRICS), 256, 9))
                steps = changes(mutated, t, prob[t], values, coeff)
                for b, step in enumerate(steps):
                    original = one + baseline[b, a]
                    wrong, partial, fixed = one + step[:, :2]
                    errors.append(float(abs(original - fixed).max()))
                    metrics = measures(
                        y[:, None], one, original, wrong, partial, fixed, middle, late
                    )
                    stats += metrics.mean(-1) / 5
                assert b == 4
                total = (stats * doc["prob"][t]).sum(-1)
                for e, environment in enumerate(inc.s.ENVS):
                    key = f"{environment}/{schedule}/all"
                    output.setdefault(key, {}).setdefault(arm, {})[run.ORDERS[r]] = (
                        total[:, :, 128 * e : 128 * (e + 1)].mean(-1).tolist()
                    )
    return output, max(errors)


def summarize(panels):
    prior = json.loads(f.WEIGHTS.read_text())
    data = {}
    errors = []
    for key in panels[0]:
        data[key] = {}
        ix = prior["keys"].index("R5124/" + key)
        for a in MODELS:
            arm = f.CANDIDATES[a]
            records = np.array(
                [
                    [p[key][arm][direction] for direction in run.ORDERS[1:]]
                    for p in panels
                ]
            )
            assert records.shape == (4, 2, 2, len(METRICS))
            combined = records.mean((0, 1))
            data[key][arm] = {}
            for k, kind in enumerate(run.KINDS):
                terms = dict(zip(METRICS, combined[k].tolist(), strict=True))
                expected = prior["results"][arm]["penalized"]["means"][kind][ix]
                errors.append(abs(terms["rawGain"] - expected))
                assert (
                    abs(terms["correctVsWrong"] - terms["rawGain"] + terms["wrongGain"])
                    < 1e-14
                )
                data[key][arm][kind] = terms
    assert len(data) == 4 and max(errors) < 1e-12
    return data, max(errors)


def report():
    ref = json.loads((f.ROOT / "rtm-autoresearch-5124-wait-trial.json").read_text())
    entries, key, docs = archive.seal.load()
    assert key == ref["seal"]
    with archive.trial_context():
        head, files, labels = archive.prior.outcomes(entries, key)
    assert (
        head == ref["publication"]
        and {str(k): v for k, v in files.items()} == ref["sources"]
    )
    rows, errors, gaps = [], [], []
    with (
        np.load(run.PATH) as reads,
        patch.object(f, "value", archive.forecast.value),
    ):
        np.testing.assert_array_equal(reads["ordinary"], [6, 0])
        for i, (doc, (y, _)) in enumerate(zip(docs, labels, strict=True)):
            gaps.append(run.check(i, reads))
            values = archive.forecast.duration.verify(i)
            record, error = panel(i, doc, y, values, reads[f"panel{i}"])
            rows.append(record)
            errors.append(error)
            print(i, gaps[-1], error, file=sys.stderr, flush=True)
    result, check = summarize(rows)
    return {
        "run": 5267,
        "registration": run.REG,
        "reader": f.pred.sha(run.PATH),
        "archive": key,
        "metrics": METRICS,
        "kinds": run.KINDS,
        "panels": rows,
        "results": result,
        "maxReadError": max(gaps),
        "maxPredictionError": max(errors),
        "maxMeanError": check,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
