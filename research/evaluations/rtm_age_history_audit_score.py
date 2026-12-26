"""R1150. Evaluate downstream impact with one historical orientation audit."""

import argparse

import numpy as np
import rtm_age_history_audit as audit
import torch

test, study = audit.test, audit.study
LOCK = "1ab234cc89e4a5c56208bf9a01e2e79cb8267ca00922b1d487edae60fade0f8d"


def history(w, first, later):
    bad = audit.hypotheses(first)
    fixed = bad.copy()
    i = np.arange(16)
    fixed[i, i] = fixed[i, i, ::-1]
    np.testing.assert_array_equal(fixed, np.broadcast_to(first, fixed.shape))
    paths = np.concatenate((first[None], bad, fixed))
    state = audit.replay(w, paths)[0]
    return audit.replay(state, np.broadcast_to(later, paths.shape))[2]


def block(params, y, indices, rates):
    if np.all(indices < 64):
        panel = "pairs"
        actual = indices[:, None] * 2 + np.arange(2)
    else:
        assert np.all(indices >= 64)
        panel = "mixed"
        actual = 64 + indices[:, None]
    ids = actual[..., None] * 64 + np.arange(64)
    metrics = {"rate": abs(rates[1:17] - rates[0])}
    truth = y[ids]
    err = 0.0
    for name, z in params.items():
        pred = study.curve.value(tuple(v[ids] for v in z), rates[:, :, None, None])
        diff = float(abs(pred[17:] - pred[0]).max())
        err = max(err, diff)
        assert diff < 1e-10
        metrics["shift_" + name] = abs(pred[1:17] - pred[0]).mean((-1, -2))
        loss = ((pred[:17] - truth) ** 2).mean((-1, -2))
        metrics["gain_" + name] = loss[1:] - loss[0]
    return panel, metrics, err


def summary(items):
    values = {k: np.concatenate([vs[k] for _, vs in items]) for k in items[0][1]}
    out = {}
    for name in items[0][0]:
        hit = np.concatenate([x[name] for x, _ in items])
        assert hit.shape == (1024,)
        result = {"hit": float(hit.mean())}
        for k, v in values.items():
            avg = (hit[:, None] * v).mean(0)
            result[k] = {"mean": float(avg.mean()), "lag": avg.tolist()}
        out[name] = result
    main = out["variance"]
    passed = all(
        main["rate"]["mean"] > v["rate"]["mean"]
        for n, v in out.items()
        if n not in ("perfect", "variance")
    ) and all(
        main[k]["mean"] > max(0.0, out["uniform"][k]["mean"])
        for k in main
        if k.startswith("gain_")
    )
    return {"pass": passed, "trials": len(hit), "policies": out}


def report(model):
    locked = test.b.fresh.read(audit.PATH)
    assert test.digest(locked) == LOCK and locked == audit.prepare()
    doc = test.b.fresh.read(study.archive(None))
    assert test.digest(doc) == audit.stream.DIRECT
    key, _, _, internal = study.source(model)
    params = study.source(None)[3] | internal
    inp = test.data.score.controls()
    y = np.concatenate([inp[k][1].ravel() for k in ("pairs", "mixed")])
    result = {"pairs": [], "mixed": []}
    err = 0.0
    for (plan, start, w, first, later, idx), row in zip(
        audit.blocks(doc), locked["rows"], strict=True
    ):
        assert row["seed"] == plan["seed"] and row["start"] == start
        rates = history(w, first, later)
        orig = np.array(plan["layouts"]["blocked"]["rates"]["forget"])[idx]
        np.testing.assert_allclose(rates[0], orig, atol=1e-12, rtol=0)
        panel, metrics, recovered = block(params, y, idx, rates)
        err = max(err, recovered)
        success = {k: np.diag(v) for k, v in row["choices"].items()}
        success["perfect"] = np.ones(16)
        result[panel].append((success, metrics))
    tables = {k: summary(v) for k, v in result.items()}
    return {
        "run": 1150,
        "heldTargets": 12288,
        "newTargets": 0,
        "model": model,
        "source": key,
        "choices": LOCK,
        "restoreError": err,
        "pass": all(k["pass"] for k in tables.values()),
        **tables,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS, required=True)
    test.b.decoder.print_report(report(parser.parse_args().model))
