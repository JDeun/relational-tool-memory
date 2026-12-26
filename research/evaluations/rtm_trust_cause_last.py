"""R1685. Use the latest actual verification's marginal evidence to gate a frozen read."""

import json
from time import perf_counter

import numpy as np
import rtm_trust_cause_conditional_score as study
import torch

seal, net = study.seal, study.fit
panel = seal.panel
LOCK = "a0c85ec31b1a943b97430cd29a8f53382f8aff218c6639ccc4e5f2888b9d8e07"
POST = "9e2bf85902efb3c528d40fabfcc239898838814ed0bdd691934b73c2fda523b0"
PATH = seal.root / "rtm-autoresearch-1685-last.npz"
TIMES = seal.root / "rtm-autoresearch-1685-times.json"
EPS = 1e-12
MODES = ("agree", "oppose", "any")


def replay(args, ledger, rates, ref, verify=False):
    first, prior, rows, error = args
    steps = sorted(ledger)
    assert len(steps) == 8 and len(rows) == 64

    def read(stop, answers):
        return panel.source.age.filter_age(
            first, prior, rows[:stop], answers, error, rates
        )[0]

    original = read(64, ledger)
    np.testing.assert_allclose(original, ref, atol=1e-10, rtol=0)
    latest = np.full(64, -1, dtype=int)
    without = original.copy()
    for t, end in zip(steps, steps[1:] + [64], strict=True):
        prefix = {s: ledger[s] for s in steps if s < t}
        alt = read(end, prefix)
        np.testing.assert_allclose(alt[:t], original[:t], rtol=0, atol=1e-10)
        latest[t:end] = t
        without[t:end] = alt[t:end]
        if verify:
            restored = read(end, prefix | {t: ledger[t]})
            np.testing.assert_allclose(restored, original[:end], rtol=0, atol=1e-10)
            flipped = read(
                64, {s: 1 - b if s >= end else b for s, b in ledger.items() if s != t}
            )
            np.testing.assert_allclose(flipped[:end], alt, rtol=0, atol=1e-10)
    return latest, without


def history():
    items, _, key = seal.load()
    h, _ = panel.source.learn()
    weights = panel.b.decoder.RevisionWeights.load(panel.b.decoder.plan.WEIGHTS)
    select = panel.source.plan.select
    records = []
    for i, item in enumerate(items):
        ref = 2 * np.asarray(item["x"])[..., 8:].reshape(32, 64, 4, 2)
        with panel.fresh.active(item["version"]):
            observations = select.initial_states(weights, item, i, item["matched"], 2)
            for j, (initial, rows, ledger) in enumerate(observations):
                model = select.state(initial)
                args = (
                    (model.fixed + model.waiting).numpy(),
                    model.entry.sum(0)[0].numpy(),
                    [(a.numpy(), c.numpy(), p, r) for a, c, p, r in rows],
                    model.error,
                )
                records.append(
                    replay(args, ledger, h[3:4], ref[j], verify=j in (0, 16))
                )
        assert len(records) == 32 * (i + 1)
        print(item["version"], len(records), flush=True)
    latest, alt = map(np.stack, zip(*records, strict=True))
    return key, latest, alt


def factor(z):
    return study.transfer.factors.factors(z)


def direction(x):
    return np.where(abs(x) > EPS, np.sign(x), 0).astype(np.int8)


def gate(delta, move):
    sign = direction(delta)
    cross = sign * direction(move)
    return {"agree": cross > 0, "oppose": cross < 0, "any": sign != 0}


def prepare():
    assert seal.sha(net.PATH) == LOCK and seal.sha(study.baseline.PATH) == POST
    start = perf_counter()
    key, latest, alt = history()
    elapsed = perf_counter() - start
    with (
        np.load(net.PATH, allow_pickle=False) as f,
        np.load(study.baseline.PATH, allow_pickle=False) as g,
    ):
        assert key == str(f["source"]) and tuple(f["names"]) == net.ARMS
        assert tuple(g["names"]) == study.transfer.KINDS
        values = dict(zip(net.ARMS, f["joint"], strict=True))
        options = {k: values[k] for k in study.transfer.KINDS}
        options.update(
            dict(
                zip(
                    ["post_" + k for k in study.transfer.KINDS], g["joint"], strict=True
                )
            )
        )
        off = values["no_relation"]
    assert len(options) == 12
    a, c, _ = factor(off)
    b, d, _ = factor(alt.reshape(-1, 4, 2))
    delta = np.where((a > 0) & (b > 0) & (latest.ravel() >= 0), c - d, 0.0)
    cond = study.transfer.factors.ratio(off[..., 1], off.sum(-1))
    p = off[..., 1].sum(-1)
    slope = a * (cond[:, 1] - cond[:, 2])
    out, masks = {}, {}
    for k, z in options.items():
        move = factor(z)[1] - c
        forecast = z[..., 1].sum(-1)
        np.testing.assert_allclose(forecast, p + slope * move, rtol=0, atol=1e-10)
        for name, mask in gate(delta, move).items():
            label = k + "_" + name
            masks[label] = mask
            out[label] = np.where(mask, forecast, p)
    for name, s in (("extra", 1), ("remove", -1)):
        out[name] = p + slope * ((c + s * delta).clip(0, 1) - c)
    np.testing.assert_allclose(
        out["remove"],
        p + slope * np.where((a > 0) & (b > 0) & (latest.ravel() >= 0), d - c, 0),
        rtol=0,
        atol=1e-10,
    )
    forecasts = np.stack(list(out.values()))
    assert (
        forecasts.shape == (38, 16384)
        and forecasts.min() >= -1e-12
        and forecasts.max() <= 1 + 1e-12
    )
    return {
        "source": np.array(key),
        "weights": np.array(LOCK),
        "post": np.array(POST),
        "latest": latest,
        "without": alt,
        "delta": delta,
        "names": np.array(list(out)),
        "masks": np.stack(list(masks.values())),
        "tool": forecasts.clip(0, 1),
    }, elapsed


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc, elapsed = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(
                {"run": 1685, "historySeconds": elapsed, "source": seal.sha(PATH)},
                f,
                indent=2,
            )
            f.write("\n")
    print(seal.sha(PATH))
