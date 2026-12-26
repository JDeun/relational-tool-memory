"""R2976–2980. Upper bound gains of any per-request convex routing policy."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_paired_cost as costs
import torch

prev = costs.prev
COLUMNS = (
    "keep",
    "all",
    "cost0",
    "cost1",
    "cost2",
    "oracle",
    "fixedGain",
    "variableGain",
    "variableMass",
)


def bound(pred, y, b):
    # Predictions (..., candidate, time). Return one vector per time point.
    lo = pred.min(-2)
    hi = pred.max(-2)
    q = np.clip(y, lo, hi)
    variable = hi > lo
    raw = (b - y) ** 2
    gain = raw - (q - y) ** 2
    actual = raw[..., None, :] - (pred - y[..., None, :]) ** 2
    assert (gain[..., None, :] + 1e-14 >= actual).all()
    route = np.divide(q - lo, hi - lo, out=np.zeros_like(q), where=variable)
    assert route.min() >= 0 and route.max() <= 1
    np.testing.assert_allclose(q, (1 - route) * lo + route * hi, rtol=0, atol=1e-14)
    return np.concatenate(
        [actual, np.stack((gain, gain * ~variable, gain * variable, variable), -2)], -2
    )


def evaluate(n, row, src, prior):
    original, b, y, masks, *_ = row[0][1]
    z = costs.signed.signals(n, row)
    all_pred = prev.predict(
        row, np.array(prior["folds"][str(n)]["all"]["theta"]), "all"
    )
    weights = src["fits"][str(n)]["weights"]
    paired = [
        costs.signed.calculate(row, z, np.array(weights[str(k)]["theta"]))[1][
            :, :, :, :6
        ]
        for k in costs.COSTS
    ]
    v = bound(
        np.stack([original, all_pred, *paired], -2),
        y[:, None, None, None],
        b[:, None, :, None],
    )
    score = np.einsum("hspmkt,p->hsmkt", v, prev.old.W)
    return np.einsum("hsmkt,lht->hslmk", score, masks), masks.sum(-1)


def summarize(scores, src, ref):
    num, den = (np.stack(q) for q in zip(*scores, strict=True))
    rows = {}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(prev.old.cohorts.SCHEDULES):
            for r, phase in enumerate(prev.bounds.PHASES):
                key = f"{env}/{schedule}/{phase}"
                count = den[:, r, sl].sum(-1)
                np.testing.assert_array_equal(count, src["rows"][key]["counts"])
                a = num[:, sl, t, r].sum(1)
                by = a / count[:, None, None]
                m = a.sum(0) / count.sum()
                base = np.array(ref["rows"][key]["byTrial"])[..., 0]
                paid = np.array(src["rows"][key]["byTrial"])[..., 0].reshape(5, 3, 7)[
                    :, :, :6
                ]
                compare = np.concatenate([base[:, 1:13].reshape(5, 2, 6), paid], 1)
                np.testing.assert_allclose(
                    by[:, :, :5],
                    base[:, :1, None] - compare.transpose(0, 2, 1),
                    atol=1e-13,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    by[:, :, 5], by[:, :, 6] + by[:, :, 7], atol=1e-13, rtol=0
                )
                rows[key] = {
                    "counts": count.tolist(),
                    "byTrial": by.tolist(),
                    "gains": dict(zip(prev.MODELS, m.tolist(), strict=True)),
                }
    return rows


def report(lock):
    sources = []
    digest = lock
    for run in (
        "2975-paired-cost",
        "2968-dispersion",
        "2962-signed",
        "2950-reconsider",
    ):
        path = prev.ROOT / f"rtm-autoresearch-{run}.json"
        assert prev.fit.model.sha(path) == digest
        data = json.loads(path.read_text())
        sources.append(data)
        digest = data["source"]
    src, ref, _, prior = sources
    scores = [
        evaluate(n, row, src, prior)
        for n, row in zip(prev.TRIALS, prev.load(), strict=True)
    ]
    return {
        "run": 2980,
        "source": lock,
        "models": prev.MODELS,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "rows": summarize(scores, src, ref),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
