"""R3973-3984. Attribute crossed-write gains before and after the trust gate."""

import json

import numpy as np
import rtm_carry_online_budget_crossed_writes_score as old
import torch

bank = old.bank
score = old.score
source = bank.ROOT / "rtm-autoresearch-3972-crossed-writes.json"
terms = ["bilinear", "remainder", "tanh", "asymmetry", "cost"]


def breakdown(raw, baseline, start, target, d):
    assert raw.shape[:3] == (5, 2, 4)
    raw = raw.swapaxes(0, 1)
    z, z0 = raw
    s = np.tanh(z)
    c = 0.5 * s + (0.5 - baseline) * abs(s)
    base = start + d * baseline
    e = target - base
    ed = e * d
    parts = np.stack(
        [
            ed * z0,
            ed * (z - z0),
            ed * (s - z),
            2 * ed * (0.5 - baseline) * abs(s),
            -((d * c) ** 2),
        ]
    )
    signed = np.tanh(raw)
    rate = baseline + signed * np.where(signed < 0, baseline, 1 - baseline)
    actual = (target - start) ** 2 - (target - (start + d * rate)) ** 2
    unchanged = (target - start) ** 2 - e**2
    error = np.max(abs(parts.sum(0) - (actual[0] - unchanged)))
    return np.concatenate(
        (
            parts.mean(1),
            actual.mean(1),
            np.broadcast_to(unchanged, (1, *actual.shape[2:])),
        )
    ), float(error)


def load_signals(x, original, locks, prior):
    with np.load(bank.dual.fit.base.rank.PATH) as f:
        h = f["h"][list(bank.dual.SLOTS)] / f["scale"]
    raw = []
    for i in range(5):
        path = bank.output(i)
        assert old.sha(path) == prior["files"][i]
        with np.load(path) as f:
            internal = bank.validate(f, x, original, locks, i)[0]
        with np.load(bank.train.output(bank.dual.train.SEEDS[i])) as f:
            w = f["w_internal"]
            mat = w[0] @ h @ w[1].T
            approx = np.einsum("bi,kij,bj->bk", x[:, 0], mat, x[:, 1])
            np.testing.assert_allclose(
                approx[original], f["scores"][4], atol=1e-10, rtol=0
            )
        raw.append([internal, approx])
    return np.stack(raw)


def report():
    assert (
        old.sha(old.SOURCE) == old.LOCK
        and old.sha(old.study.TABLE) == old.study.TABLE_LOCK
    )
    ref = json.loads(old.SOURCE.read_text())
    prior = json.loads(source.read_text())
    assert (
        prior["run"] == 3972
        and prior["bank"] == old.BANK
        and prior["source"] == old.LOCK
    )
    table = np.array(
        json.loads(old.study.TABLE.read_text())["development"]["direction"]["beta"]
    )
    features, x, keys, codes, original, locks = bank.plan()
    assert bank.digest(x) == old.BANK and list(locks) == ref["weights"]
    signals = load_signals(x, original, locks, prior)
    rows = {}
    errors = []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == bank.RUNS[i]
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            effects, err = old.evaluate(
                panel,
                i,
                t,
                features,
                keys,
                codes,
                signals,
                table,
                measure=breakdown,
                channels=8,
            )
            errors.append(err)
            for j, env in enumerate(("usual", "shifted")):
                for name, flag in meta[2].items():
                    mask = flag & (np.arange(256)[:, None] // 128 == j)
                    key = f"{env}/{schedule}/{name}"
                    tag = f"{n}/{key}"
                    values = effects[:, :, mask].mean(-1)
                    internal, linear, base = values[5:]
                    contrast = values @ np.array([1, -1, -1, 1])
                    saved = ref["trials"][str(n)]["rows"][key]
                    expected = prior["rows"][tag]
                    errors.extend(
                        [
                            abs(internal - expected["gains"][0]).max(),
                            abs(contrast[5] - expected["joint"][0]),
                            abs(linear[0] - saved[4]),
                            abs(base - saved[5]).max(),
                            abs(contrast[:5].sum() - contrast[5]),
                        ]
                    )
                    rows[tag] = {
                        "values": values.tolist(),
                        "interaction": contrast.tolist(),
                        "delta": [internal[0] - linear[0], contrast[5] - contrast[6]],
                    }
    assert len(rows) == 72 and max(errors) < 2e-15
    paired = np.array([v["delta"] for k, v in rows.items() if k.endswith("/all")])
    counts = (paired > 0).sum(0)
    means = paired.reshape(3, 4, 2).mean(1)
    passed = bool((counts >= 8).all() and (means > 0).all())
    doc = {
        "run": 3984,
        "registration": "3e463f77",
        "source": old.sha(source),
        "hessian": old.sha(bank.dual.fit.base.rank.PATH),
        "channels": terms + ["internal", "linearized", "off"],
        "cells": prior["cells"],
        "delta": ["AA", "interaction"],
        "rows": rows,
        "counts": counts.tolist(),
        "means": means.tolist(),
        "maxError": float(max(errors)),
        "pass": passed,
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
