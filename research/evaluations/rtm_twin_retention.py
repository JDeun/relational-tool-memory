"""R948. Factorial intervention on historical evidence under matched changing worlds."""

import argparse

import numpy as np
import rtm_twin_selection as select
import torch

run, b, trial = select.run, select.b, select.trial
LOCK = run.root / "rtm-autoresearch-948-forecasts.json.gz"


def replay(initial, rows, ledger):
    model = select.state(initial)
    return [
        select.budget.update(model, row, ledger.get(i)) for i, row in enumerate(rows)
    ]


def prepare():
    doc, key = run.published()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    sets = []
    for i, v in enumerate(run.versions):
        item = doc["entries"][str(v)]
        candidates = []
        with select.twins.active(v):
            for active in (False, True):
                group = []
                for j, (initial, rows, ledger) in enumerate(
                    select.initial_states(weights, item, i, [active] * 16, 1)
                ):
                    values = [replay(initial, rows, l) for l in ({}, ledger)]
                    if active == item["matched"][j]:
                        for p, n in zip(values, ("none", "all"), strict=True):
                            np.testing.assert_allclose(
                                p, item["cells"][j][n], rtol=0, atol=1e-10
                            )
                    group.append(values)
                assert len(group) == 16
                candidates.append(group)
        sets.append(candidates)
        print(v, flush=True)
    a = np.asarray(sets).reshape(2, 4, 2, 16, 2, 64)
    np.testing.assert_array_equal(a[0, :, :, :, 0], a[1, :, :, :, 0])
    return {
        "run": 948,
        "source": key,
        "versions": list(run.versions),
        "forecasts": sets,
    }


def describe(delta, mask, indices):
    counts = mask.sum(-1)
    sums = np.where(mask, delta, 0.0).sum(-1)
    assert (counts > 0).all() and counts.shape == (4, 8)
    draws = sums[indices].sum((1, 2)) / counts[indices].sum((1, 2))
    return {
        "requests": int(mask.sum()),
        "gain": float(sums.sum() / counts.sum()),
        "families": (sums.sum(-1) / counts.sum(-1)).tolist(),
        "bounds": np.quantile(draws, [0.025, 0.975]).tolist(),
    }, draws


def contrasts(delta, phase, indices):
    assert delta.shape == phase.shape == (4, 8, 2, 64)
    masks = {
        "before": phase == 0,
        "rule": phase == 1,
        "fault": phase == 2,
        "ruleReturn": phase == 3,
        "faultReturn": phase == 4,
    }
    aligned = {
        k: (m.any(2), np.where(m, delta, 0.0).sum(2) / (1 + (m.sum(2) == 2)))
        for k, m in masks.items()
    }
    result = {}
    for name, (m, d) in aligned.items():
        result[name] = describe(d, m, indices)[0]
        if name != "before":
            result[name + "First4"] = describe(d, m & (m.cumsum(-1) <= 4), indices)[0]
    change, rule = aligned["rule"]
    fault, broken = aligned["fault"]
    np.testing.assert_array_equal(change, fault)
    result["difference"] = describe(broken - rule, change, indices)[0]
    return result


def report():
    lock = b.fresh.read(LOCK)
    doc, key = run.published()
    assert (
        lock["source"] == key
        and lock["run"] == 948
        and lock["versions"] == list(run.versions)
    )
    probs = np.asarray(lock["forecasts"])
    assert probs.shape == (8, 2, 16, 2, 64) and 0 <= probs.min() <= probs.max() <= 1
    ys, phases, match, ref = [], [], [], []
    for v in run.versions:
        item = doc["entries"][str(v)]
        y, phase, _ = run.signed.decode(
            v, item, b.fresh.read(run.target(v)), key, select.twins.active
        )
        ys.append(y[:16])
        phases.append(phase[:16])
        match.append(item["matched"][:16])
        ref.append([[c["none"], c["all"]] for c in item["cells"][:16]])
    chosen = np.where(np.asarray(match)[:, :, None, None], probs[:, 1], probs[:, 0])
    drift = float(np.abs(chosen - np.array(ref)).max())
    assert drift <= 1e-10 and match[:4] == match[4:]
    y = np.asarray(ys)
    losses = (probs - y[:, None, :, None, :]) ** 2
    gains = (
        (losses[:, 0] - losses[:, 1]).reshape(2, 4, 16, 2, 64).transpose(1, 2, 0, 3, 4)
    )
    types = np.array(phases).reshape(2, 4, 16, 64).transpose(1, 2, 0, 3)
    assert (np.array(match).sum(1) == 8).all()
    indices = (
        np.arange(4)[None, :, None],
        np.random.default_rng(94801).integers(8, size=(50000, 4, 8)),
    )
    results = {}
    for name, flag in (("matched", True), ("unmatched", False)):
        mask = np.asarray(match[:4]) == flag
        d = gains[mask].reshape(4, 8, 2, 2, 64)
        phase = types[mask].reshape(4, 8, 2, 64)
        results[name] = {
            n: contrasts(d[:, :, :, j], phase, indices)
            for j, n in enumerate(("none", "eight"))
        }
    main = results["matched"]["eight"]
    success = min(main["difference"]["families"]) > 0 and all(
        main[k]["bounds"][0] > 0 for k in ("difference", "ruleReturn", "faultReturn")
    )
    return {
        "run": 948,
        "source": trial.digest(lock),
        "maxDrift": drift,
        "newTargets": 0,
        "heldTargets": 8192,
        "results": results,
        "pass": success,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    torch.set_num_threads(1)
    if parser.parse_args().lock:
        assert not LOCK.exists()
        doc = prepare()
        b.fresh.write(LOCK, doc)
        print(trial.digest(doc))
    else:
        b.decoder.print_report(report())
