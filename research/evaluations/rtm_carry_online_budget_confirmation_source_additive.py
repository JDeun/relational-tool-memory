"""R5616. Pool two frozen single-event reads on the archived R5615 samples."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_sample as sample
import torch

s, base, source = sample.s, sample.base, sample.source
REG = "01e6a62c7f2c23da4354c957ee81906747ab91e3"
LOCK = "0a543818ff1d6d50da78add07300795ac3529716a6c5ec36d8aabf0d7b2bd0b5"
DEST = source.ROOT / "rtm-autoresearch-5616-confirmation-source-additive.json"
RAW = DEST.with_suffix(".npz")
ANCHORS = [source.KEYS.index((0, 1, k)) for k in (1, 0)]
COUNTS = np.stack((base.K, base.N - base.K), axis=-1)
TOL = 1e-10


def additive(x):
    """Apply a fixed per-rotation map to observable counts in success/failure order."""
    if x.ndim != 3 or x.shape[:2] != (3, len(source.KEYS)):
        raise ValueError("Expected three rotations of centered initial views")
    events = x[:, ANCHORS]
    if not np.isfinite(events).all():
        raise ValueError("Invalid single-event feature")
    return COUNTS @ events


def span(x):
    """Diagnostic inverse only. The learned heads never see these coefficients."""
    events = x[:, ANCHORS]
    matrices = [*events, events.reshape(6, -1)]
    info = []
    for matrix in matrices:
        # Recover both count coordinates and then the analytic log likelihood
        # ratio. The last system requires one decoder shared by all rotations.
        ideal = np.tile(np.eye(2), (len(matrix) // 2, 1))
        inverse, _, rank, singular = np.linalg.lstsq(matrix, ideal, rcond=TOL)
        rows = matrix.reshape(-1, 2, matrix.shape[1])
        residual = (COUNTS @ rows) @ inverse - COUNTS
        info.append(
            {
                "rank": int(rank),
                "singular": singular.tolist(),
                "countError": float(abs(residual).max()),
                "logOddsError": float(abs(residual @ np.log([1.8, 0.2])).max()),
            }
        )
    return {"rotations": info[:3], "shared": info[-1]}


def views_for(trial):
    original = sample.views_for(trial)
    views = [additive(x) for x in original]
    np.testing.assert_array_equal(views[sample.INDEX], original[sample.INDEX])
    checks = {name: span(x) for name, x in zip(s.NAMES[:-1], views, strict=True)}
    return views, checks


def compare(rates, pred, old_counts):
    """Max deviations over individual writers, rotations, both laws and all keys."""
    i = sample.INDEX
    previous = s.forecast(old_counts)
    errors = {
        "rate": float(abs(rates[i] - old_counts).max()),
        "prediction": float(abs(pred[i] - previous).max()),
    }
    if not max(errors.values()) < 1e-8:
        raise ArithmeticError("R5615 two-count control did not replay")
    return errors, [
        float(abs(rates[0] - rates[i]).max()),
        float(abs(pred[0] - pred[i]).max()),
    ]


def summarize(scores, flags, gain, gaps):
    direct = scores[:, :, sample.INDEX, 0]
    hidden = scores[:, :, 0, 0]
    return {
        **sample.summarize(scores, flags),
        "pairedGain": sample.describe(gain),
        "gainWins": (gain > 0).sum(0).tolist(),
        "maxAbsBrierGap": abs(hidden - direct).max(0).tolist(),
        "gaps": sample.describe(gaps),
        "maxAbsRateGap": float(gaps[:, 0].max()),
        "maxAbsPredictionGap": float(gaps[:, 1].max()),
    }


def study(name, draws, args, prior, old_scores, old_rates):
    trials, diagnostics = zip(*(views_for(v) for v in base.trials(name)), strict=True)
    assert len(trials) == 5
    assert old_scores.shape == (
        *draws.shape[:2],
        len(sample.CELLS),
        len(s.NAMES),
        len(sample.FIELDS),
    )
    assert old_rates.shape == (*draws.shape[:2], len(s.NAMES), 5, 3, len(source.KEYS))
    scores = np.empty_like(old_scores)
    flags = np.empty((*draws.shape[:2], len(sample.GATES)), bool)
    rates = np.empty_like(old_rates)
    gaps = np.empty((*draws.shape[:2], 2))
    paired = np.empty((*draws.shape[:2], len(s.NAMES), 2))
    worst = 0.0
    replay = {"rate": 0.0, "prediction": 0.0}
    for i, batch in enumerate(draws):
        for j, draw in enumerate(batch):
            a, grad = sample.rates(trials, sample.supervision(draw))
            worst = max(worst, grad)
            pred = s.forecast(a)
            paired[i, j, :, 0] = (
                abs(a - old_rates[i, j]).reshape(len(s.NAMES), -1).max(1)
            )
            paired[i, j, :, 1] = (
                abs(pred - s.forecast(old_rates[i, j])).reshape(len(s.NAMES), -1).max(1)
            )
            err, gaps[i, j] = compare(a, pred, old_rates[i, j, sample.INDEX])
            for key, value in err.items():
                replay[key] = max(value, replay[key])
            scores[i, j], flags[i, j] = sample.pack(s.evaluate(pred, *args, prior))
            rates[i, j] = a
    replay["metrics"] = float(
        abs(scores[:, :, :, sample.INDEX] - old_scores[:, :, :, sample.INDEX]).max()
    )
    assert max(replay.values()) < 1e-8
    gain = old_scores[..., 0] - scores[..., 0]
    sizes = [
        {
            **summarize(scores[i], flags[i], gain[i], gaps[i]),
            "pairedGaps": sample.describe(paired[i]),
            "pairedMax": paired[i].max(0).tolist(),
        }
        for i in range(len(draws))
    ]
    stable = sample.CELLS.index(("stable", 16))
    return {
        "sizes": sizes,
        "span": list(diagnostics),
        "maxResidual": worst,
        "replayError": replay,
        "stable16Improved": bool(gain[-1, :, stable, 0].mean() > 0),
        "sampleReliable": sizes[-1]["sampleReliable"],
        "pass": sizes[-1]["pass"],
    }, {
        "scores": scores,
        "flags": flags,
        "rates": rates,
        "gain": gain,
        "gaps": gaps,
        "paired": paired,
    }


def load_draws(archive, parent):
    assert int(archive["run"]) == 5615 and str(archive["registration"]) == sample.REG
    for key, expected in (
        ("arms", s.NAMES),
        ("fields", sample.FIELDS),
        ("gates", sample.GATES),
        ("sizes", sample.SIZES),
        ("keys", source.KEYS),
        ("trainKeys", np.array(source.KEYS)[s.TRAIN]),
    ):
        np.testing.assert_array_equal(archive[key], expected)
    draws = archive["draws"]
    assert draws.shape == (len(sample.SIZES), sample.REPEATS, s.TRAIN.sum(), 2)
    tables = sample.distributions(parent)
    for size, batch in zip(sample.SIZES, draws, strict=True):
        for j, draw in enumerate(batch):
            np.testing.assert_array_equal(draw, sample.draw(tables, size, j))
    return draws


@torch.no_grad()
def report():
    sha = base.run.read.sha
    assert sha(sample.DEST) == LOCK and sha(source.DEST) == base.run.LOCK
    assert sha(source.ref.DEST) == source.LOCK and sha(s.sym.archive(5611)) == s.PRIOR
    previous = json.loads(sample.DEST.read_text())
    assert previous["run"] == 5615 and previous["registration"] == sample.REG
    assert previous["reference"] == source.LOCK and previous["source"] == sample.LOCK
    assert sha(sample.DEST.with_suffix(".npz")) == previous["raw"]
    parent = json.loads(source.ref.DEST.read_text())
    prior = json.loads(s.sym.archive(5611).read_text())
    args = (*base.truth(parent), parent)
    doc = {
        "run": 5616,
        "registration": REG,
        "source": LOCK,
        "sourceRaw": previous["raw"],
        "prior": s.PRIOR,
        "reference": source.LOCK,
        "reads": base.READS,
        "sizes": sample.SIZES,
        "repeats": sample.REPEATS,
        "minimum": 60,
        "cells": sample.CELLS,
        "arms": s.NAMES,
        "fields": sample.FIELDS,
        "gates": sample.GATES,
        "rankTolerance": TOL,
        "axes": {
            **previous["axes"],
            "gain": "size repeat cell arm. R5615 minus R5616 added Brier.",
            "gaps": "size repeat maximum absolute hidden vs counts rate and prediction gap.",
            "paired": "size repeat arm maximum absolute R5615 vs R5616 rate and prediction gap.",
            "span": "writer, arm, rotation or shared. Single-event order is success then failure.",
        },
    }
    with np.load(sample.DEST.with_suffix(".npz")) as f:
        draws = load_draws(f, parent)
        raw = {"draws": draws, "trainKeys": f["trainKeys"], "keys": f["keys"]}
        for name in base.READS:
            doc[name], metrics = study(
                name, draws, args, prior[name], f[name + "_scores"], f[name + "_rates"]
            )
            for key, value in metrics.items():
                raw[name + "_" + key] = value
    np.testing.assert_allclose(
        raw["qwen_rates"][:, :, sample.INDEX],
        raw["gemma_rates"][:, :, sample.INDEX],
        rtol=0,
        atol=1e-12,
    )
    for key in ("pass", "sampleReliable"):
        doc[key] = all(doc[name][key] for name in base.READS)
    return doc, raw


def save(doc, raw):
    doc["raw"] = base.run.read.write_arrays(
        RAW,
        run=5616,
        registration=REG,
        arms=s.NAMES,
        fields=sample.FIELDS,
        gates=sample.GATES,
        sizes=sample.SIZES,
        **raw,
    )
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    assert DEST.read_text() == data
    print(base.run.read.sha(DEST), doc["raw"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    save(*report())
