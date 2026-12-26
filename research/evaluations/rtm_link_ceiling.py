"""R1175. Oracle diagnostic only. Use labels after locking all R1174 policies."""

import argparse
import json

import numpy as np
import rtm_link_value_score as trial
import torch

test, task, audit = trial.test, trial.task, trial.audit


def bounds(pred, y):
    clean = pred[0]
    bad = pred[1:]
    loss = (bad - y) ** 2
    axes = tuple(range(1, bad.ndim))
    gain = (loss - (clean - y) ** 2).mean(axes)
    target = np.clip(y, np.minimum(clean, bad), np.maximum(clean, bad))
    free = (loss - (target - y) ** 2).mean(axes)
    oracle = np.maximum(0, gain)
    assert np.all(free >= oracle - 1e-13)
    return gain, oracle, free


def report(model=None):
    saved = json.loads(
        (test.root / f"rtm-autoresearch-1174-{model or 'direct'}.json").read_bytes()
    )
    assert saved["choices"] == trial.LOCK
    src, _, _, params = audit.study.source(model)
    assert src == saved["input"]
    choices = test.b.fresh.read(trial.v.PATH)
    assert test.digest(choices) == trial.LOCK
    plans = test.b.fresh.read(audit.study.archive(None))
    assert test.digest(plans) == choices["plans"]
    inp = test.data.score.controls()
    y = np.concatenate([inp[k][1].ravel() for k in ("pairs", "mixed")])
    rows = {n: {"pairs": [], "mixed": []} for n in params}
    for j, (_, _, w, x, later, idx) in enumerate(audit.blocks(plans)):
        _, _, states = task.effects(w, x)
        rates = audit.replay(states, np.broadcast_to(later, (len(states), 16, 2)))[2][
            :-2
        ]
        actual = idx[:, None] * 2 + np.arange(2) if idx[0] < 64 else 64 + idx[:, None]
        ids = actual[..., None] * 64 + np.arange(64)
        hit = (np.array(choices["blocks"][j][trial.PRIMARY]) * task.swap.MASK).sum(1)
        for name, z in params.items():
            p = audit.study.curve.value(
                tuple(v[ids] for v in z), rates[..., None, None]
            )
            gain, oracle, free = bounds(p, y[ids])
            row = {
                "primary": float((hit * gain).mean()),
                "alwaysRepair": float(gain.mean()),
                "oracle": float(oracle.mean()),
                "free": float(free.mean()),
                "harmRate": float((gain < 0).mean()),
            }
            rows[name]["pairs" if idx[0] < 64 else "mixed"].append(row)
    results = {}
    for n, entry in rows.items():
        results[n] = {}
        for k, series in entry.items():
            assert len(series) == 64
            avg = {m: float(np.mean([r[m] for r in series])) for m in series[0]}
            prior = saved["readers"][n][k]["methods"][trial.PRIMARY]["mean"]
            assert abs(avg["primary"] - prior["gain"]) < 1e-14
            assert abs(avg["alwaysRepair"] - prior["damageBrier"]) < 1e-14
            results[n][k] = {
                "mean": avg,
                "blocks": series,
                "excluded": avg["oracle"] < 0.0005,
            }
    return {
        "run": 1175,
        "newTargets": 0,
        "choices": trial.LOCK,
        "input": src,
        "readers": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    test.b.decoder.print_report(report(parser.parse_args().model))
