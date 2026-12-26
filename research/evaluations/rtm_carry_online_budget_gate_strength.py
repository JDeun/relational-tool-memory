"""R5135. Separate the direction of the relation effect from its amplitude."""

import json

import numpy as np
import rtm_carry_online_budget_wait_trial as trial
import torch

forecast, seal = trial.forecast, trial.seal
REG = "9edd000dd508826806db7a91e5f87bae037b7532"
TOL = 1e-14
SOURCE = forecast.ROOT / "rtm-autoresearch-5124-wait-trial.json"


def evaluate(i, doc, labels, record):
    y, masks = labels
    prob, _ = forecast.inputs(i, doc)
    weights = forecast.coefficients(i)
    values = forecast.duration.verify(i)
    rows = {}
    hashes = []
    for t, name in enumerate(forecast.SCHEDULES):
        p = doc["one"][t]
        error = y[:, None] - p
        totals = np.zeros((6, 3, 256, 64))
        for step in forecast.changes(doc, t, prob[t], values, weights):
            hashes.append(forecast.raw.digest(p + step))
            assert hashes[-1] == record["hashes"][len(hashes) - 1]
            on, off, odds, outcome = (
                step[:, forecast.METHODS.index(k)]
                for k in ("internal", "off", "waitOdds", "waitOutcome")
            )
            d = on - off

            def gain(z, error=error):
                return error**2 - (error - z) ** 2

            terms = (
                gain(off),
                2 * (error - off) * d,
                d * d,
                gain(on),
                gain((on + off) / 2),
                gain((odds + outcome) / 2),
            )
            for h, term in enumerate(terms):
                totals[h] += (term * doc["prob"][t, :, :, None]).sum(-2) / 5
        for j, env in enumerate(trial.score.ENVS):
            sl = slice(j * 128, (j + 1) * 128)
            for part, mask in masks.items():
                assert mask[sl].any()
                rows[f"{env}/{name}/{part}"] = (
                    totals[:, :, sl][:, :, mask[sl]].mean(-1).T
                )
    assert len(hashes) == 10 and hashes == record["hashes"] and len(rows) == 24
    return rows


def optimum(row):
    base, a, b, on, mid, fixed = map(float, row)
    assert b >= 0 and (b > 0 or a == 0)
    scale = min(1.0, max(0.0, a / (2 * b))) if b else 0.0
    gain = scale * (a - scale * b)
    best = base + gain
    grid = np.linspace(0, 1, 257)
    assert gain >= 0 and best >= max(mid, on) - TOL
    assert (base + grid * (a - grid * b)).max() <= best + TOL
    return {
        "off": base,
        "A": a,
        "B": b,
        "on": on,
        "mid": mid,
        "fixed": fixed,
        "scale": scale,
        "improvement": gain,
        "ceiling": best,
        "versusFixed": best - fixed,
    }


def summarize(ref, panels):
    assert len(panels) == 4
    keys = sorted(ref["means"])
    assert all(sorted(rows) == keys for rows in panels)
    whole = [k for k in keys if k.endswith("/all")]
    assert len(whole) == 4 and len(keys) == 24
    result = {}
    errors = []
    for j, arm in enumerate(forecast.CANDIDATES):
        rows = {}
        for key in keys:
            stack = np.stack([r[key][j] for r in panels])
            for index, row in enumerate(stack):
                base, a, b, on, mid, _fixed = row
                target = ref["panels"][index]["rows"][key]["means"][j]
                errors.extend(
                    [
                        abs(base - target[forecast.METHODS.index("off")]),
                        abs(on - target[0]),
                        abs(base + a - b - on),
                        abs(base + 0.5 * a - 0.25 * b - mid),
                    ]
                )
            rows[key] = stack.mean(0)
        cells = {k: optimum(v) for k, v in rows.items()}
        average = optimum(np.mean([rows[k] for k in whole], axis=0))
        result[arm] = {
            "rows": cells,
            "average": average,
            "positiveDirections": sum(cells[k]["A"] > 0 for k in whole),
            "oracleWins": sum(cells[k]["versusFixed"] > TOL for k in whole),
            "fixedLosses": sum(
                cells[k]["fixed"] < -TOL for k in keys if k not in whole
            ),
            "offLosses": sum(cells[k]["off"] < -TOL for k in keys if k not in whole),
        }
    assert max(errors) < 1e-12
    return result, float(max(errors))


def report():
    ref = json.loads(SOURCE.read_text())
    assert ref["run"] == 5124 and tuple(ref["methods"]) == tuple(forecast.METHODS)
    items, key, docs = seal.load()
    assert key == ref["seal"]
    with trial.trial_context():
        head, sources, labels = trial.prior.outcomes(items, key)
    assert (
        head == ref["publication"]
        and {str(k): v for k, v in sources.items()} == ref["sources"]
    )
    records = json.loads(seal.SEAL.read_text())["predictions"]
    panels = [
        evaluate(i, *args)
        for i, args in enumerate(zip(docs, labels, records, strict=True))
    ]
    result, err = summarize(ref, panels)
    return {
        "run": 5135,
        "registration": REG,
        "trial": seal.sha(SOURCE),
        "seal": key,
        "maxError": err,
        "fields": ["off", "A", "B", "on", "mid", "fixed"],
        "panels": [{k: v.tolist() for k, v in d.items()} for d in panels],
        "results": result,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
