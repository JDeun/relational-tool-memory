"""R3470–3472. Compare full versus fixed cause inputs with identical calls."""

import json

import numpy as np
import rtm_carry_online_budget_centroid as experiment
import rtm_carry_online_budget_trial_checks as audit
import torch

seal = audit.seal
frozen = experiment.frozen
cause = experiment.cause
METHODS = frozen.METHODS[:6]


def old(z, arm, d, docs):
    def read(k, index):
        s = z[f"prior_{k}_{arm}"]
        return (1 / (1 + 0.25 * np.exp(-2 * s)))[:, :, index]

    first = read("initial", docs[0]["index"])
    last = first.copy()
    last[(slice(None), slice(None), *docs[1]["positions"])] = read(
        "refresh", docs[1]["index"]
    )
    rows = [
        cause.score.trial.evaluate(d, a, b)[0] for a, b in zip(first, last, strict=True)
    ]
    return {key: np.mean([r[key][:6] for r in rows], axis=0) for key in rows[0]}


def fresh(z, arm, doc, y, mask):
    with np.load(frozen.PATH) as f, np.load(seal.data.PATH) as d:
        pack = {}
        for stage in experiment.STAGES:
            pack[stage + "_scores"] = z[f"new_{stage}_{arm}"]
            pack[stage + "_index"] = f[stage + "_index"]
        first, last = frozen.rates(d, pack)
    local = {**doc, "first": first, "last": last}
    rows = {}
    for t, s in enumerate(seal.SCHEDULES):
        gains = audit.moments(local, y, t)[:6]
        check = audit.trial.gains(local, y, t)[:6]
        np.testing.assert_allclose(gains, check, atol=1e-15, rtol=0)
        x = (gains * doc["prob"][t, :, :, None]).sum(2)
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(128 * j, 128 * (j + 1))
            for k, m in mask.items():
                rows[f"3456/{env}/{s}/{k}"] = x[:, sl][:, m[sl]].mean(1)
    return rows


def summarize(tables):
    main = [k for k in sorted(tables["actual"]) if k.endswith("/all")]
    assert len(main) == 12
    raw, constant = [
        np.stack([tables[arm][k] for k in main]).reshape(3, 4, 6)
        for arm in experiment.ARMS
    ]
    delta = raw - constant
    assert not delta[:, :, 5].any()
    wins = (delta > 0).sum((0, 1))
    direct = int((raw[:, :, 0] > raw[:, :, 1]).sum())
    effect = delta.mean(1)
    passed = bool(
        (effect[:, 0] > 0).all()
        and wins[0] >= 9
        and (effect[:, 0] > effect[:, 1]).all()
    )
    return {
        "methods": METHODS,
        "order": main,
        "wins": wins.tolist(),
        "gain": effect.tolist(),
        "actual": raw.mean(1).tolist(),
        "constant": constant.mean(1).tolist(),
        "winsDirect": direct,
        "pass": passed,
        "forecast": bool(wins[0] >= 7 and direct <= 6),
    }


def report():
    with np.load(experiment.PATH) as f:
        z = dict(f)
    assert z["ordinary"].tolist() == [6, 0] and tuple(z["seeds"]) == frozen.SEEDS
    np.testing.assert_array_equal(z["mean"], experiment.centroid())
    assert tuple(z["sources"]) == (*cause.SOURCES, experiment.LOCK)
    for name, (_, prior) in experiment.material().items():
        np.testing.assert_allclose(z[name + "_actual"], prior, rtol=0, atol=1e-9)
    d, docs = cause.validate()
    items, key, doc = seal.load()
    results = json.loads(audit.PATH.read_text())
    assert results["seal"] == key
    observations = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert results["sources"][str(v)] == seal.sha(path)
        observations.append(
            audit.trial.decode(item, seal.panel.b.fresh.read(path), key)
        )
    y, phase = map(np.concatenate, zip(*observations, strict=True))
    mask = audit.trial.masks(y, phase, items)
    tables = {
        arm: old(z, arm, d, docs) | fresh(z, arm, doc, y, mask)
        for arm in experiment.ARMS
    }
    ref = {
        k: v[:6]
        for k, v in json.loads(frozen.SCORE.read_text())["average"]["rows"].items()
    }
    ref.update(
        {
            "3456/" + k: [v["mean"][m] for m in METHODS]
            for k, v in results["rows"].items()
        }
    )
    assert (
        len(ref) == 72
        and tables["actual"].keys() == ref.keys() == tables["constant"].keys()
    )
    err = max(abs(tables["actual"][k] - v).max() for k, v in ref.items())
    assert err < 1e-15
    return {
        "run": 3472,
        "source": seal.sha(experiment.PATH),
        "trial": seal.sha(audit.PATH),
        "mean": z["mean"].tolist(),
        "maxError": float(err),
        "tables": {
            k: {tag: x.tolist() for tag, x in v.items()} for k, v in tables.items()
        },
        **summarize(tables),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
