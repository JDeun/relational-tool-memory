"""R1161. Measure downstream restoration and task accuracy after a swap repair."""

import argparse

import numpy as np
import rtm_age_history_repair as task
import torch

test, audit, prev = task.test, task.audit, task.prev
study = audit.study


def metrics(z, rates, y, indices):
    actual = (
        indices[:, None] * 2 + np.arange(2)
        if indices[0] < 64
        else 64 + indices[:, None]
    )
    ids = actual[..., None] * 64 + np.arange(64)
    pred = study.curve.value(tuple(v[ids] for v in z), rates[..., None, None])
    err = float(abs(pred[-2:] - pred[0]).max())
    assert err <= 1e-10
    dist = ((pred[1:-2] - pred[0]) ** 2).mean((1, 2, 3))
    loss = ((pred[:-2] - y[ids]) ** 2).mean((1, 2, 3))
    return err, dist, loss[1:] - loss[0]


def summarize(rows):
    result = {}
    for name in rows[0]:
        means = {
            k: {q: float(np.mean([row[name][k][q] for row in rows])) for q in v}
            for k, v in rows[0][name].items()
        }
        best = means["table"]
        ok = best["gain"] > max(0, means["uniform"]["gain"]) and all(
            best["restored"] > v["restored"] for k, v in means.items() if k != "table"
        )
        result[name] = {"pass": ok, "methods": means}
    return result


def report(model, lock):
    inputs = prev.read(None, prev.DIRECT) | prev.read(model, lock)
    plans = test.b.fresh.read(study.archive(None))
    assert test.digest(plans) == audit.stream.DIRECT
    params = study.source(None)[3] | study.source(model)[3]
    inp = test.data.score.controls()
    y = np.concatenate([inp[k][1].ravel() for k in ("pairs", "mixed")])
    entries = {"pairs": [], "mixed": []}
    err = 0.0
    for j, (plan, _, w, x, later, idx) in enumerate(audit.blocks(plans)):
        _, values, states = task.effects(w, x)
        rates = audit.replay(states, np.broadcast_to(later, (len(states), 16, 2)))[2]
        expected = np.array(plan["layouts"]["blocked"]["rates"]["forget"])[idx]
        np.testing.assert_allclose(rates[0], expected, rtol=0, atol=1e-12)
        row = {}
        for name, z in params.items():
            drift, dist, gain = metrics(z, rates, y, idx)
            err = max(err, drift)
            methods = inputs[name]["blocks"][j] | {
                "uniform": np.full((120, 16), 1 / 16)
            }
            row[name] = {}
            for method, p in methods.items():
                p = np.array(p)
                hit = (p * task.swap.MASK).sum(-1)
                row[name][method] = task.impact(p, values) | {
                    "damage": float(dist.mean()),
                    "restored": float((hit * dist).mean()),
                    "gain": float((hit * gain).mean()),
                }
        entries["pairs" if idx[0] < 64 else "mixed"].append(row)
    tables = {k: summarize(v) for k, v in entries.items()}
    return {
        "run": 1161,
        "newTargets": 0,
        "sourcePanelTargets": 12288,
        "model": model,
        "choices": lock,
        "direct": prev.DIRECT,
        "restoreError": err,
        "pass": all(v["pass"] for t in tables.values() for v in t.values()),
        **tables,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS, required=True)
    parser.add_argument("--digest", required=True)
    args = parser.parse_args()
    test.b.decoder.print_report(report(args.model, args.digest))
