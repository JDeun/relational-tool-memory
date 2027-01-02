"""R5615. Train the pre-reply gate with shared, finite multinomial samples."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate as s
import torch

base = s.base
source = s.source
REG = "c17b99aefe9253f8e12123252d2cc13dd02e4b38"
LOCK = "1ab3f82e5f6ff5793324b2d669f0b6b9fae6d578a5784332b46fc050cca11a2e"
PARENT = source.ROOT / "rtm-autoresearch-5613-confirmation-source-gate.json"
DEST = source.ROOT / "rtm-autoresearch-5615-confirmation-source-sample.json"
SIZES = (128, 2048, 32768)
REPEATS = 64
FIELDS = (
    "brier",
    "excess",
    "falseMass",
    "missedMass",
    "transition",
    "decompositionError",
    "firstError",
    "restoreError",
)
GATES = ("improved", "transition", "combined", "beatsCounts", "pass")
CELLS = tuple((law, n) for law in base.LAWS for n in source.TEST)
INDEX = s.NAMES.index("counts")


def distributions(parent):
    # Joint (historical count, correctness of Q), only for stable training lengths.
    e, _, q = source.BITS.T
    hit = (e == q).astype(int)
    cells = []
    for n in source.TRAIN:
        rows = parent["stable"][str(n)]["counts"]
        table = np.empty((n + 1, 2))
        for k, group in enumerate(rows):
            label = np.array([v["labelMass"] for v in group["rows"]])
            table[k] = [label[np.arange(8), idx].sum() for idx in (1 - hit, hit)]
        assert (table >= 0).all() and abs(table.sum() - 1) < 1e-12
        cells.append(table)
    return cells


def draw(tables, size, repeat):
    rng = np.random.default_rng(np.random.SeedSequence([5615, size, repeat]))
    counts = []
    for n, table in zip(source.TRAIN, tables, strict=True):
        if table.shape != (n + 1, 2):
            raise ValueError("Misaligned history lengths")
        row = rng.multinomial(size, table.ravel()).reshape(n + 1, 2)
        assert row.sum() == size
        counts.append(row)
    return np.concatenate(counts)


def supervision(counts):
    if (
        counts.shape != (int(s.TRAIN.sum()), 2)
        or (counts < 0).any()
        or counts.sum() <= 0
    ):
        raise ValueError("Invalid training sample")
    m = counts.sum(1)
    totals = [m[base.N[s.TRAIN] == n].sum() for n in source.TRAIN]
    if len(set(totals)) != 1:
        raise ValueError("Training lengths must have equal total weight")
    return m / m.sum(), np.clip((counts[:, 1] + 7) / (m + 10), 0.501, 0.899)


def views_for(trial):
    raw = trial[base.NAMES.index("raw")]
    return [s.initial(z) for z in [*trial[:6], raw[..., 12:14]]]


def rates(trials, training):
    mass, success = training
    weights = np.tile(mass / 3, 3)
    labels = np.tile(success, 3)
    values = []
    worst = 0.0
    for writer in trials:
        result = []
        for j, x in enumerate(writer):
            h = s.gate.fit(
                x[:, s.TRAIN].reshape(-1, x.shape[-1]), weights, labels, True
            )
            if j == 0:
                primary = h
            worst = max(worst, h["stationarity"])
            result.append(s.gate.accuracy(x, 0.25 * base.D, h))
        result.append(s.gate.accuracy(np.zeros_like(writer[0]), 0.25 * base.D, primary))
        values.append(np.stack(result))
    a = np.stack(values, axis=1)
    assert (a[-1] == 0.7).all() and (a[..., base.N == 0] == 0.7).all()
    return a, worst


def pack(doc):
    stats = []
    for cell, key in zip(doc["cells"], CELLS, strict=True):
        assert (cell["law"], cell["n"]) == key
        row = []
        for name in s.NAMES:
            g = cell["scores"][name]
            flip = all(
                not v[q] for v in g["conflicts"].values() for q in ("missed", "false")
            )
            row.append(
                [
                    g["brier"][1],
                    g["excess"][1],
                    g["falseMass"],
                    g["missedMass"],
                    float(flip),
                    g["decompositionError"],
                    g["firstError"],
                    g["restoreError"],
                ]
            )
        stats.append(row)
    stats = np.array(stats)
    beats = bool((stats[:, 0, 0] < stats[:, INDEX, 0]).all())
    flags = [
        doc["improved"],
        doc["transition"],
        doc["improved"] and doc["transition"],
        beats,
        doc["pass"],
    ]
    assert not flags[-1] or (flags[2] and beats)
    return stats, np.array(flags, bool)


def describe(a):
    return {
        "mean": a.mean(0).tolist(),
        "percentiles": np.percentile(a, [5, 50, 95], axis=0).tolist(),
    }


def summarize(scores, flags):
    # Aggregate only after evaluating each training draw on the whole population.
    assert len(scores) == len(flags) == REPEATS
    totals = flags.sum(0)
    direct = scores[:, :, INDEX, 0]
    hidden = scores[:, :, 0, 0]
    return {
        "counts": dict(zip(GATES, totals.tolist(), strict=True)),
        "metrics": describe(scores),
        "hiddenMinusCounts": describe(hidden - direct),
        "countsWins": (direct < hidden).sum(0).tolist(),
        "transitionCounts": scores[..., 4].sum(0).astype(int).tolist(),
        "sampleReliable": bool(totals[2] >= 60),
        "pass": bool(totals[-1] >= 60),
    }


def study(name, draws, args, prior, exact):
    trials = [views_for(v) for v in base.trials(name)]
    replay, worst = rates(trials, s.training(args[2]))
    err = float(abs(replay - exact).max())
    assert err < 1e-12
    scores = np.empty((len(SIZES), REPEATS, len(CELLS), len(s.NAMES), len(FIELDS)))
    flags = np.empty((len(SIZES), REPEATS, len(GATES)), bool)
    values = np.empty((len(SIZES), REPEATS, *replay.shape))
    sizes = []
    for i, batch in enumerate(draws):
        for j, sample in enumerate(batch):
            a, grad = rates(trials, supervision(sample))
            worst = max(worst, grad)
            v = s.evaluate(s.forecast(a), *args, prior)
            scores[i, j], flags[i, j] = pack(v)
            values[i, j] = a
        sizes.append(summarize(scores[i], flags[i]))
        print("scored", name, SIZES[i], sizes[-1]["counts"], flush=True)
    return (
        {
            "sizes": sizes,
            "maxResidual": worst,
            "replayError": err,
            "stable16Improved": bool(
                scores[-1, :, 1, 0, 0].mean() < scores[0, :, 1, 0, 0].mean()
            ),
            "sampleReliable": sizes[-1]["sampleReliable"],
            "pass": sizes[-1]["pass"],
        },
        scores,
        flags,
        values,
    )


@torch.no_grad()
def report():
    sha = base.run.read.sha
    assert sha(PARENT) == LOCK and sha(source.DEST) == base.run.LOCK
    assert sha(source.ref.DEST) == source.LOCK and sha(s.sym.archive(5611)) == s.PRIOR
    assert sha(PARENT.with_suffix(".npz")) == json.loads(PARENT.read_text())["raw"]
    parent = json.loads(source.ref.DEST.read_text())
    prior = json.loads(s.sym.archive(5611).read_text())
    args = (*base.truth(parent), parent)
    tables = distributions(parent)
    draws = np.stack(
        [[draw(tables, size, i) for i in range(REPEATS)] for size in SIZES]
    )
    raw = {
        "draws": draws,
        "trainKeys": np.array(source.KEYS)[s.TRAIN],
        "keys": source.KEYS,
    }
    doc = {
        "run": 5615,
        "registration": REG,
        "source": LOCK,
        "reference": source.LOCK,
        "sizes": SIZES,
        "repeats": REPEATS,
        "minimum": 60,
        "cells": CELLS,
        "arms": s.NAMES,
        "fields": FIELDS,
        "gates": GATES,
        "axes": {
            "draws": "size repeat trainKey miss/hit",
            "scores": "size repeat cell arm field",
            "rates": "size repeat arm writer rotation key",
            "flags": "size repeat gate",
            "percentiles": [5, 50, 95],
        },
    }
    with np.load(PARENT.with_suffix(".npz")) as f:
        for name in base.READS:
            (
                doc[name],
                raw[name + "_scores"],
                raw[name + "_flags"],
                raw[name + "_rates"],
            ) = study(name, draws, args, prior[name], f[name + "_accuracy"])
    np.testing.assert_allclose(
        raw["qwen_rates"][:, :, INDEX],
        raw["gemma_rates"][:, :, INDEX],
        rtol=0,
        atol=1e-12,
    )
    for k in ("pass", "sampleReliable"):
        doc[k] = all(doc[name][k] for name in base.READS)
    doc["raw"] = base.run.read.write_arrays(
        DEST.with_suffix(".npz"),
        run=5615,
        registration=REG,
        arms=s.NAMES,
        fields=FIELDS,
        gates=GATES,
        sizes=SIZES,
        **raw,
    )
    return doc


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    result = report()
    payload = (
        json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as f:
            f.write(payload)
    assert DEST.read_text() == payload
    print(base.run.read.sha(DEST))
    print("sample", result["sampleReliable"], "internal", result["pass"])
