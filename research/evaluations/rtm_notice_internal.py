"""R798. Separate a frozen language judgment from the evidence for trusting it."""

import json

import numpy as np
import rtm_notice_tempered as tempered
import rtm_notice_trial as lm
import torch

trial = tempered.trial
ROOT = lm.ROOT


def calibrate(train, values):
    pos, neg = train.mean(axis=(0, 1, 2))
    if abs(pos - neg) < 1e-10:
        return np.zeros_like(values)
    return np.clip(2 * (values - neg) / (pos - neg) - 1, -1, 1)


def readouts(model):
    f = ROOT / f"rtm-autoresearch-791-{model}.json.gz"
    archive = lm.infer.fresh.read(f)
    meta = json.loads((ROOT / "rtm-autoresearch-791-notices.json").read_bytes())
    (ref,) = [x for x in meta["results"] if x["model"] == model]
    assert ref["sha256"] == lm.infer.hidden.sha256_file(f)
    assert archive["model"] == model and archive["input"] == meta["input"] == lm.digest(lm.infer.inputs())
    assert ref["ordinaryPreserved"]
    return [np.asarray(archive[k]).reshape(3, *lm.SHAPE, 17)[:, :, :, 0, :, 0] for k in ("on", "off")]


def arms(on, off, i):
    train = np.arange(3) != i
    return {
        "internal": calibrate(on[train], on[i]),
        "off": calibrate(on[train], off[i]),
        "refittedOff": calibrate(off[train], off[i]),
        "parsed": np.broadcast_to(np.array([1.0, -1.0]), on[i].shape),
    }


def interpret(z, final, r):
    observation = 0.5 + z * (final - 0.5)
    trust = 0.5 + 0.75 * (tempered.switch.switching(observation) - 0.5)
    prior = 0.5 + z * (trust - 0.5)
    return trial.cue.update(r, prior[..., None])


def compare(x, y, novel, senses, previous):
    a, c, d, r, final, label, swap, u = trial.paths(x, y)
    rng = np.random.default_rng(79201)
    order = np.vstack([np.stack([rng.permutation(32) for _ in range(512)])] * 2)
    np.testing.assert_array_equal(y[order, :8], label)
    unseen = novel.reshape(32, 64)[order, :8]
    results = {}
    for name, rates in trial.schedules().items():
        mismatch = ~((u < rates) ^ swap)
        loss = {"ignore": (d - label) ** 2}
        for k, sign in senses.items():
            z = sign[order, swap.astype(int), mismatch.astype(int)]
            pred = c + interpret(z, final, r) * (a - c)
            loss[k] = (pred - label) ** 2
        ref = previous[name]
        region = slice(None)
        if "after" in ref:
            ref = ref["after"]
            region = slice(16, 24)
        brier = {k: float(v[:, region].mean()) for k, v in loss.items()}
        assert abs(brier["parsed"] - ref["brier"]["adaptive"]) < 1e-12
        assert abs(brier["ignore"] - ref["brier"]["ignore"]) < 1e-12
        gain = {k: v - brier["internal"] for k, v in brier.items() if k != "internal"}
        novel_gain = {
            k: float((v - loss["internal"])[:, region][unseen[:, region]].mean())
            for k, v in loss.items()
            if k != "internal"
        }
        utility = gain["ignore"] >= {"random": -0.0005, "drop": -0.001, "recovery": -0.001}.get(name, 0.001)
        passed = utility
        if name in ("high", "low"):
            passed &= all(gain[k] >= 0.002 and novel_gain[k] >= 0 for k in senses if k != "internal")
        results[name] = {"brier": brier, "gains": gain, "novelGains": novel_gain, "utility": utility, "pass": passed}
    return {
        "scenarios": results,
        "policyPass": all(x["utility"] for x in results.values()),
        "internalPass": all(x["pass"] for x in results.values()),
    }


def audit(sources, reader=readouts, run=798):
    previous = json.loads((ROOT / "rtm-autoresearch-794-tempered.json").read_bytes())["cohorts"]
    assert tuple(k for k, *_ in sources) == lm.RUNS
    results = {}
    for model in lm.infer.MODELS:
        on, off = reader(model)
        results[model] = {}
        for i, (k, x, y, novel, seal) in enumerate(sources):
            ref = previous[str(k)]
            assert ref["source"] == seal
            results[model][str(k)] = compare(x, y, novel, arms(on, off, i), ref["scenarios"])
    return {
        "run": run,
        "newTargets": 0,
        "earlyTargets": 768,
        "models": results,
        "advance": any(all(r["internalPass"] for r in rows.values()) for rows in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    lm.b.decoder.print_report(audit(list(trial.cue.symmetric.cohorts())))
