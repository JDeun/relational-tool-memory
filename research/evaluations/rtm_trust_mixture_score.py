"""R1266–67. Compare fixed timing mixtures and quantify limited switching headroom."""

import argparse
import json

import numpy as np
import rtm_trust_mixture as study
import torch

trial = study.bounds.trial
seal, score, b = trial.seal, trial.score, trial.b
MODES = ("D", "M", "H")


def evaluate(items, y, phase, arms, models, counts):
    ok = np.array([e["matched"] for e in items], bool)
    assert ok.shape == (4, 32) and (ok.reshape(4, 2, 16).sum(-1) == 8).all()

    def take(z):
        return z[ok].reshape(4, 2, 8, 64)

    def cost(z):
        assert z.shape == y.shape == (4, 32, 64) and z.min() >= 0 and z.max() <= 1
        return (z - y) ** 2

    state = take(phase)
    assert np.isin(state, np.arange(5)).all() and (state[:, 1] == 0).all()
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(4, 32, -1)[
        ..., 0
    ][ok]
    assert novel.any() and not novel.all()
    full = np.ones_like(state, bool)
    legacy = {
        k: cost(np.array([e["predictions"][k] for e in items]))
        for k in items[0]["predictions"]
    }
    assert len(legacy) == 17
    new = {k: cost(x) for k, x in arms.items()}
    np.testing.assert_allclose(new["D"], legacy["age_duration"], atol=1e-10, rtol=0)
    direct = legacy | {k: new[k] for k in MODES}
    for m in MODES:
        for label in study.bounds.REFERENCE:
            direct[m + "_" + label] = new[m + "_" + label]
    assert len(direct) == 29
    best = min(direct, key=lambda k: direct[k][ok].mean())
    rows = {}
    for m in MODES:
        for label in (*study.bounds.REFERENCE, *seal.MODELS):
            name = m + "_" + label
            loss = new[name]
            refs = {k: v for k, v in direct.items() if k != name}
            if label in models:
                refs["same_model_B"] = cost(models[label])
            vs = {
                k: score.compare(take(v - loss), full, counts) for k, v in refs.items()
            }
            delta = take(new[m] - loss)
            phases = {
                n: score.compare(delta, state == i, counts)
                for i, n in enumerate(score.NAMES)
            }
            safety = {
                "dynamic": float(delta[:, 0].mean()),
                "stable": float(delta[:, 1].mean()),
                "novel": float(delta.reshape(64, 64)[novel].mean()),
                "mismatch": float((new[m] - loss)[~ok].mean()),
            }
            ceiling = study.bounds.frontier(delta.reshape(64, 64))
            headroom = {
                s: float(
                    (direct[best] - new[m])[ok].mean() + ceiling[s][:, k].mean() / 64
                )
                for s, k in (("two", 8), ("free", 64))
            }
            passed = (
                all(score.better(v) for v in vs.values())
                and min(safety.values()) >= 0
                and phases["changedRule"]["bounds"][0] > 0
                and all(phases[k]["gain"] >= 0 for k in score.NAMES[2:])
            )
            rows[name] = {
                "brier": float(loss[ok].mean()),
                "vs": vs,
                "safety": safety,
                "phase": phases,
                "pass": bool(passed),
                "ceiling": headroom,
            }
    return {
        "best": best,
        "brier": {k: float(v[ok].mean()) for k, v in direct.items()},
        "rows": rows,
    }


def report(lock):
    data = b.fresh.read(study.PATH)
    assert study.digest(data) == lock and data == study.prepare()
    prior = json.loads((study.root / "rtm-autoresearch-1044-trial.json").read_bytes())
    items, models, key = seal.load()
    assert key == data["source"] == study.bounds.LOCK == prior["commitment"]
    obs = []
    for e in items:
        v = e["version"]
        path = seal.target(v)
        ref = prior["outcomes"][str(v)]
        arc = b.fresh.read(path)
        assert (
            ref["sha256"] == seal.sha(path)
            and arc["publication"] == ref["publication"] == study.bounds.HEAD
        )
        obs.append(trial.decode(v, e, arc, key))
    counts = score.draws()
    panels = {}
    for name, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        y, phase = map(np.stack, zip(*obs[sl], strict=True))
        preds = {k: np.array(v)[sl] for k, v in data["arms"].items()}
        old = {m: np.array(v["predictions"])[sl] for m, v in models.items()}
        p = evaluate(items[sl], y, phase, preds, old, counts)
        for k in items[0]["predictions"]:
            assert abs(p["brier"][k] - prior["panels"][name]["brier"][k]) < 1e-12
        panels[name] = p
    passes = {
        k: all(p["rows"][k]["pass"] for p in panels.values())
        for k in panels["usual"]["rows"]
    }
    return {
        "runs": [1266, 1267],
        "source": lock,
        "newTargets": 0,
        "eligible": False,
        "panels": panels,
        "primary": "M_olmo-1b",
        "criteria": passes,
        "pass": all(passes["M_" + m] for m in models),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
