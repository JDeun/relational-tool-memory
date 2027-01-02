"""R946. Reconsider when to verify after each reached, non-target observation."""

import argparse

import numpy as np
import rtm_twin_opportunities as opportunity
import torch

run = opportunity.run
paths, twins, b, trial = run.paths, run.twins, run.b, run.trial
p, provider = paths.p, paths.provider
budget = p.budget
training = budget.training
root = run.root
PRICES = root / "rtm-autoresearch-946-prices.json"
LOCK = root / "rtm-autoresearch-946-forecasts.json.gz"
NAMES = ("contrast", "value", "disagreement", "cause")


def metrics(x):
    old = p.metrics(x)
    mass = x.sum((-2, -1))
    pos = x[..., 1, :].sum(-1)
    rates = np.divide(pos, mass, out=np.zeros_like(pos), where=mass > 0)
    contrast = np.abs(rates[..., 2] - rates[..., 1]) * mass[..., 1:].sum(-1)
    old["contrast"] = np.where(mass[..., 1:].min(-1) > 0, contrast, 0.0)
    return {k: old[k] for k in NAMES}


def price(values):
    n, m = values.shape
    assert n == 128 and m in (8, 32)
    future = np.full((m + 1, 3), -np.inf)
    future[:, 0] = 0
    prices = np.zeros((m, 3))
    for j in reversed(range(m)):
        for remaining in range(1, min(m - j, 2) + 1):
            wait = future[j + 1, remaining]
            take = future[j + 1, remaining - 1]
            future[j, remaining] = np.maximum(wait, take + values[:, j]).mean()
            if remaining < m - j:
                prices[j, remaining] = wait - take
    assert np.isfinite(prices).all() and prices.min() >= 0
    return prices


def initial_states(weights, entry, i, flags, limit):
    for v in training.replay.pilot.study.RUNS[:limit]:
        provider.select_fixture(v)
        scopes = entry["data"]["groups"][str(v)]
        records = {
            (s["split"], s["group"]): provider.calibration_masks(
                s["meta"], s["events"] + [s["donor"]], s["split"], s["group"]
            )
            for s in scopes
        }
        for j, s in enumerate(scopes):
            g = j + 16 * training.replay.pilot.study.RUNS.index(v)
            steps = [k for k, row in enumerate(s["rows"]) if "degraded" in row]
            initial, inputs, ledger = budget.history.initialize(
                weights, s, records, (g + i) % 4, (g // 4 + i) % 2, flags[g], steps
            )
            yield initial, inputs[2], ledger


def state(initial):
    models, w = initial
    first = (w @ torch.stack([m.fixed + m.waiting for m in models])) / w.sum()
    return budget.history.ret.rel.learn.FIXED(first, models[0].entry.sum(0)[0])


def fit():
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    values = []
    record = b.fresh.read(paths.inputs.learn.PATHS)
    for i, v in enumerate(training.TRAIN):
        family, entry = (
            training.study.check.sources(str(v))
            if i < 3
            else (
                training.study.probe,
                paths.audit.signed.trial.update.read(v)["sealed"],
            )
        )
        flags = training.study.check.receipts(family, entry)
        g = np.arange(32)
        selected = flags[g, (g + i) % 4, (g // 4 + i) % 2]
        with family.fresh_domains():
            for j, (initial, rows, ledger) in enumerate(
                initial_states(weights, entry, i, selected, 2)
            ):
                model = state(initial)
                x, scheduled, forecasts = [], [], []
                for step, row in enumerate(rows):
                    if row[3] is not None:
                        x.append(budget.joint(model, row))
                        if step in ledger:
                            scheduled.append(x[-1])
                    forecasts.append(budget.update(model, row, None))
                assert len(x) == 32
                reference = record["sets"][i]["cells"][j]
                np.testing.assert_allclose(
                    scheduled, np.asarray(reference["x"])[p.EMPTY], rtol=0, atol=1e-12
                )
                np.testing.assert_allclose(
                    forecasts, reference["none"], rtol=0, atol=1e-12
                )
                values.append(x)
        print("fitted", v, flush=True)
    return {
        "run": 946,
        "versions": list(training.TRAIN),
        "source": trial.digest(record),
        "prices": {
            k: price(z).tolist() for k, z in metrics(np.asarray(values)).items()
        },
    }


def select(initial, rows, read, prices, name):
    model = state(initial)
    chosen, answers, values = [], [], []
    n = 0
    for step, row in enumerate(rows):
        reply = None
        if row[3] is not None:
            k = 2 - len(chosen)
            if k:
                margin = float(metrics(budget.joint(model, row))[name] - prices[n][k])
                if k == 32 - n or margin >= 0:
                    chosen.append(step)
                    reply = read(step)
                    answers.append(reply)
            n += 1
        values.append(budget.update(model, row, reply))
    assert n == 32 and len(chosen) == 2
    return {"steps": chosen, "replies": answers, "p": values}


def prepare():
    import json

    doc, key = run.published()
    extras = b.fresh.read(opportunity.raw)
    assert extras["source"] == key and extras["run"] == 945
    fitted = json.loads(PRICES.read_bytes())
    assert fitted["run"] == 946 and fitted["versions"] == list(training.TRAIN)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    sets = []
    for i, v in enumerate(twins.VERSIONS):
        item = doc["entries"][str(v)]
        _, steps, replies = opportunity.expand(v, item, extras["replies"][str(v)])
        cells = []
        with twins.active(v):
            for j, (initial, rows, ledger) in enumerate(
                initial_states(weights, item, i, item["matched"], 1)
            ):
                lookup = dict(zip(steps[j].tolist(), replies[j].tolist(), strict=True))
                assert all(lookup[k] == a for k, a in ledger.items())
                cell = item["cells"][j]
                pair = p.PAIRS[doc["selected"][i * 32 + j]]
                used = [cell["steps"][k] for k in pair]
                model = state(initial)
                baseline = [
                    budget.update(model, row, ledger[k] if k in used else None)
                    for k, row in enumerate(rows)
                ]
                np.testing.assert_allclose(
                    baseline, cell["p"][p.PAIRS.index(pair)], rtol=0, atol=1e-12
                )
                candidates = {
                    "original": {
                        "steps": used,
                        "replies": [lookup[k] for k in used],
                        "p": baseline,
                    }
                }
                for name in NAMES:
                    candidates[name] = select(
                        initial, rows, lookup.__getitem__, fitted["prices"][name], name
                    )
                cells.append(candidates)
        assert len(cells) == 16
        sets.append(cells)
        print("selected", v, flush=True)
    return {
        "run": 946,
        "source": key,
        "extra": trial.digest(extras),
        "training": trial.digest(fitted),
        "sets": sets,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", action="store_true")
    torch.set_num_threads(1)
    if parser.parse_args().fit:
        import json

        fitted = fit()
        with PRICES.open("x") as stream:
            json.dump(fitted, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(trial.digest(fitted))
    else:
        assert not LOCK.exists()
        doc = prepare()
        b.fresh.write(LOCK, doc)
        print(trial.digest(doc))
