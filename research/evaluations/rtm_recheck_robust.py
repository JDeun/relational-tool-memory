"""R927. Worst-case immediate value under misspecified odds of a faulty instrument."""

import argparse
import json

import numpy as np
import rtm_recheck_fresh_trial as fresh
import torch

b, trial, ROOT = fresh.b, fresh.trial, fresh.ROOT
p, learn = fresh.inputs.policy, fresh.inputs.learn
LOCK = ROOT / "rtm-autoresearch-927-choices.json.gz"
NAMES = ("low", "high", "worst")


def gains(x, weights=(0.25, 1.0, 4.0)):
    # Keep the original posterior predictions, even in the perturbed worlds.
    dy = x.sum(-3)
    before = dy[..., 1].sum(-1, keepdims=True)
    after = dy[..., 1] / dy.sum(-1)
    per_outcome = (after - before)[..., None] * (
        2 * np.arange(2) - (after + before)[..., None]
    )
    numerator = (x * per_outcome[..., None, :, :]).sum((-2, -1))
    prob = x.sum((-2, -1))

    def stress(k):
        return (numerator[..., :2].sum(-1) + k * numerator[..., 2]) / (
            prob[..., :2].sum(-1) + k * prob[..., 2]
        )

    return [stress(k) for k in weights]


def policies(x):
    low, nominal, high = gains(x)
    np.testing.assert_allclose(nominal, p.metrics(x)["value"], atol=1e-12, rtol=0)
    worst = np.minimum(low, high)
    assert (worst <= nominal + 1e-12).all()
    choices, prices = {}, {}
    for name, val in zip(NAMES, (low, high, worst), strict=True):
        price = p.opportunity(val[:128, p.EMPTY])
        margin = val[128:] - np.array(
            [price[j, 2 if i == -1 else 1] for i, j in p.NODES]
        )
        choices[name] = p.rank(margin).tolist()
        prices[name] = price.tolist()
    return {"choice": choices, "prices": prices}


def prepare():
    key, rows, x, y = p.load(learn.PATHS)
    ref, _ = p.controls(rows, x, y)
    assert b.fresh.read(learn.LOCK)["choice"] == {k: v.tolist() for k, v in ref.items()}
    ballot = b.fresh.read(ROOT / "rtm-autoresearch-922-choices.json.gz")
    assert (
        trial.digest(ballot)
        == "aa1b825e5367dcd1bd63e1d505c019f0ecd8a167c519091e8f99930c333b7425"
    )
    ref.update({k: np.array(v) for k, v in ballot["choices"].items()})
    archive, doc = fresh.published()
    assert (
        doc["commitment"]
        == "0a24d4177fbd2798c7095cf2847b2222892f59922bdc1bf31007f8345066180d"
    )
    recent = fresh.rows(archive)
    full = np.concatenate([x, np.array([s["x"] for s in recent])])
    controls = {k: np.r_[v, archive["choices"][k]] for k, v in ref.items()}
    assert np.array_equal(
        controls["value"],
        p.rank(p.margins(full[128:], p.expected(full[:128]))["value"]),
    )
    lock = {"run": 927, "source": [key, doc["commitment"]], **policies(full)}
    return lock, rows[128:] + recent, controls, archive


def labels(archive):
    t, y, phase, novel, _ = fresh.audit.load()
    ts, ys, phases, ns = [], [], [], []
    report = json.loads((ROOT / "rtm-autoresearch-923-recheck.json").read_bytes())
    for v in fresh.inputs.VERSIONS:
        item = archive["entries"][str(v)]
        assert b.decoder.sha256_file(fresh.target(v)) == report["outcomes"][str(v)]
        arc = b.fresh.read(fresh.target(v))
        assert arc["run"] == v and arc["seal"] == trial.digest(archive)
        with fresh.fresh.active(v):
            ys.extend(fresh.audit.signed.study.run.outcomes(arc | {"sealed": item}))
            phases.extend(fresh.audit.phases(item["data"])[0])
        ts.extend(item["matched"])
        ns.extend(item["data"]["novel"])
    return tuple(
        np.concatenate([a.reshape(384, -1), np.asarray(d).reshape(128, -1)]).reshape(
            4, 128, -1
        )
        for a, d in ((t, ts), (y, ys), (phase, phases), (novel, ns))
    )


def report():
    lock, rows, ref, archive = prepare()
    assert lock == b.fresh.read(LOCK)
    matched, y, phase, novel = labels(archive)
    pred = np.array([r["p"] for r in rows])
    assert pred.shape == (512, 28, 64)
    loss = (pred - y.reshape(512, 1, 64)) ** 2
    errors = {
        k: loss[np.arange(512), idx].reshape(4, 128, 64)
        for k, idx in (ref | lock["choice"]).items()
    }
    errors["random"] = loss.mean(1).reshape(4, 128, 64)
    scores = {}
    previous = json.loads((ROOT / "rtm-autoresearch-921-budget.json").read_bytes())[
        "brier"
    ]
    previous["923"] = json.loads(
        (ROOT / "rtm-autoresearch-923-recheck.json").read_bytes()
    )["brier"]
    for i, k in enumerate(["827", "848", "886", "923"]):
        base = errors["value"][i]
        for name in previous[k]:
            if name in errors:
                assert abs(previous[k][name] - errors[name][i].mean()) < 1e-12
        best = min([*ref, "random"], key=lambda n: errors[n][i].mean())
        results = {}
        for name in NAMES:
            d = base - errors[name][i]
            c = learn.score.check.compare(d)
            sel = np.array(lock["choice"][name]).reshape(4, 128)[i]
            c.update(
                brier=float(errors[name][i].mean()),
                best=best,
                vsBest=float((errors[best][i] - errors[name][i]).mean()),
                changes=int((sel != ref["value"].reshape(4, 128)[i]).sum()),
                novel=float(d[novel[i, :, 0].astype(bool)].mean()),
                matched=float(d[matched[i, :, 0].astype(bool)].mean()),
                phases={
                    label: float(d[phase[i] == j].mean())
                    for j, label in enumerate(learn.score.check.phases.NAMES)
                },
            )
            c["pass"] = (
                c["pass"]
                and c["gain"] >= 0.0005
                and c["vsBest"] > 0
                and min(
                    c["novel"],
                    c["phases"]["changedRule"],
                    c["phases"]["inspectionFault"],
                )
                >= 0
            )
            results[name] = c
        scores[k] = results
    return {
        "run": 927,
        "lock": trial.digest(lock),
        "heldTargets": 32768,
        "newTargets": 0,
        "panels": scores,
        "pass": all(v["worst"]["pass"] for v in scores.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    torch.set_num_threads(1)
    if parser.parse_args().lock:
        assert not LOCK.exists()
        doc = prepare()[0]
        b.fresh.write(LOCK, doc)
        print(trial.digest(doc))
    else:
        b.decoder.print_report(report())
