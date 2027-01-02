"""R5621. Independently draw latent types, past events and outcomes for R5620."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_likelihood as fit
import torch

s, base, source, sample = fit.s, fit.base, fit.source, fit.sample
REG = "c7c185f577267fdef77cd57e9b90eeaa71015a93"
LOCK = "6bce52f627dd6b03c6091c2c6621f377f3ff3ca9fe2a9074f4bb7d86acc5d0e6"
DEST = source.ROOT / "rtm-autoresearch-5621-confirmation-source-fresh.json"
RAW = DEST.with_suffix(".npz")
REPEATS = 256
MINIMUM = 240
SIZE = 32768


def aggregate(n, k, y):
    k, y = np.asarray(k), np.asarray(y)
    if (
        k.shape != y.shape
        or k.ndim != 1
        or k.dtype.kind not in "iu"
        or y.dtype.kind not in "iu"
        or not (np.isin(y, (0, 1)).all() and ((0 <= k) & (k <= n)).all())
    ):
        raise ValueError("Invalid episode table")
    return np.bincount(2 * k + y, minlength=2 * (n + 1)).reshape(n + 1, 2)


def draw(i, *, size=SIZE):
    rng = np.random.default_rng(np.random.SeedSequence([5621, size, i]))
    records = []
    for n in source.TRAIN:
        a = np.where(rng.integers(2, size=size), 0.9, 0.5)
        k = rng.binomial(n, a)
        y = rng.binomial(1, a)
        records.append(aggregate(n, k, y))
    return np.concatenate(records)


def study(name, draws, args, prior):
    trials = [fit.add.views_for(x)[0] for x in base.trials(name)]
    rates, fits, coef, widths = fit.train(trials, draws)
    failed = fits[..., fit.FIT_FIELDS.index("failed")].any(axis=(-1, -2))
    scores, flags = map(
        np.stack,
        zip(
            *(sample.pack(s.evaluate(s.forecast(a), *args, prior)) for a in rates),
            strict=True,
        ),
    )
    flags[failed] = False
    early = fit.early(rates)
    counts = dict(zip(sample.GATES, flags.sum(0).tolist(), strict=True))
    indices = np.array([0, sample.INDEX])
    exactFlips = scores[:, :, indices, 4].astype(bool).all(axis=1)
    raw = {
        "rates": rates,
        "fits": fits,
        "coefficients": coef,
        "scores": scores,
        "flags": flags,
        "early": early,
    }
    return {
        "counts": counts,
        "transitionAll": ((~failed[:, None]) & exactFlips).sum(0).tolist(),
        "transitionsPerCell": scores[..., 4].sum(0).astype(int).tolist(),
        "early": early.sum(0).tolist(),
        "metrics": sample.describe(scores),
        "widths": widths,
        "hiddenMinusCounts": sample.describe(
            scores[:, :, 0, 0] - scores[:, :, sample.INDEX, 0]
        ),
        "maxGradient": float(fits[..., 3:5].max()),
        "failedRepeats": int(failed.sum()),
        "sampleReliable": counts["combined"] >= MINIMUM,
        "pass": counts["pass"] >= MINIMUM,
    }, raw


@torch.no_grad()
def report():
    sha = base.run.read.sha
    if sha(fit.DEST) != LOCK:
        raise ValueError("Parent changed")
    ref = json.loads(fit.DEST.read_text())
    if (
        sha(fit.RAW) != ref["raw"]
        or sha(source.ref.DEST) != ref["reference"]
        or sha(s.sym.archive(5611)) != ref["prior"]
        or sha(source.DEST) != base.run.LOCK
    ):
        raise ValueError("Unexpected inputs")
    parent = json.loads(source.ref.DEST.read_text())
    args = (*base.truth(parent), parent)
    prior = json.loads(s.sym.archive(5611).read_text())
    draws = np.stack([draw(i) for i in range(REPEATS)])
    with np.load(fit.RAW) as previous:
        combined = np.concatenate((previous["draws"][-1], draws))
        if len(np.unique(combined, axis=0)) != len(combined):
            raise ValueError("Duplicate training draw")
    doc = {
        "run": 5621,
        "registration": REG,
        "size": SIZE,
        "minimum": MINIMUM,
        "repeats": REPEATS,
        "source": LOCK,
        "cells": sample.CELLS,
        "arms": s.NAMES,
        "fields": sample.FIELDS,
        "gates": sample.GATES,
        "fitFields": fit.FIT_FIELDS,
        "axes": {
            **{
                k: v.removeprefix("size ").replace(
                    "rates[size, repeat]", "rates[repeat]"
                )
                if isinstance(v, str)
                else v
                for k, v in ref["axes"].items()
                if k not in ("gaps", "gain", "early")
            },
            "early": "repeat arm direction (down/up), premature reversal at 12 out of 16",
            "transitionAll": "counts of draws meeting all transitions for hidden and counts respectively",
        },
        "origin": "Independent draws under the registered two-type law. Reuses frozen feature tables.",
    }
    raw = {
        "draws": draws,
        "keys": source.KEYS,
        "trainKeys": np.asarray(source.KEYS)[s.TRAIN],
    }
    for name in base.READS:
        doc[name], data = study(name, draws, args, prior[name])
        raw.update({name + "_" + k: v for k, v in data.items()})
        print(name, doc[name]["counts"], flush=True)
    np.testing.assert_allclose(
        raw["qwen_rates"][:, sample.INDEX],
        raw["gemma_rates"][:, sample.INDEX],
        atol=1e-12,
        rtol=0,
    )
    doc["joint"] = dict(
        zip(
            sample.GATES,
            (raw["qwen_flags"] & raw["gemma_flags"]).sum(0).tolist(),
            strict=True,
        )
    )
    for k in ("pass", "sampleReliable"):
        doc[k] = all(doc[name][k] for name in base.READS)
    return doc, raw


def save(doc, raw):
    doc["raw"] = base.run.read.write_arrays(
        RAW,
        run=5621,
        registration=REG,
        arms=s.NAMES,
        fields=sample.FIELDS,
        gates=sample.GATES,
        fitFields=fit.FIT_FIELDS,
        **raw,
    )
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    if DEST.read_text() != data:
        raise ValueError("Report differs")
    print(base.run.read.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    save(*report())
