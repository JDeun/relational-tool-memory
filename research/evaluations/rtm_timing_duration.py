"""R1131–32. Learn censored spell lengths from checks without cause or outcome labels."""

import argparse
from pathlib import Path

import numpy as np
import rtm_timing_inputs as source
import torch

prior, state, b, digest = source.prior, source.state, source.b, source.digest
PATH = source.timing.study.evaluate.replay.archive(1132)


def components():
    pmf = state.factors.age.baseline(64)[1]
    # Last atom represents all durations exceeding the observation horizon.
    mass = np.r_[pmf, 1 - pmf.sum()]
    index = np.minimum(np.arange(65) // 8, 3)
    parts = mass * (index[None, :] == np.arange(4)[:, None])
    weights = parts.sum(1)
    return weights, parts / weights[:, None]


def hazards(mix):
    assert mix.ndim == 2 and mix.shape[1] == 4 and mix.min() >= 0
    np.testing.assert_allclose(mix.sum(-1), 1, atol=1e-12, rtol=0)
    mass = mix @ components()[1]
    surv = mass[:, ::-1].cumsum(1)[:, ::-1]
    return np.divide(mass, surv, out=np.zeros_like(mass), where=surv > 0)[:, :64]


def run(row, onset, duration):
    n = len(onset)
    like = np.empty((n, 64))
    p = state.kernel(
        row,
        np.zeros((n, 64, 3)),
        onset=prior.hazards(onset),
        duration=hazards(duration),
        likelihood_out=like,
    )[2]
    return p, np.log(like).cumsum(1)


def mixture(p, log, w):
    m = log.max(0)
    a = np.exp(log - m) * w[:, None]
    total = a.sum(0)
    return (p * (a / total)[..., None, None]).sum(0), np.log(total) + m


def evidence(row, starts):
    w, _ = components()
    p, ell = run(row, np.repeat(starts, 4, axis=0), np.tile(np.eye(4), (2, 1)))
    old, ref = prior.run(row, starts)
    errors = []
    for j in range(2):
        idx = slice(j * 4, j * 4 + 4)
        a, z = mixture(p[idx], ell[idx], w)
        errors.extend([abs(a - old[j]).max(), abs(z - ref[j]).max()])
    assert max(errors) < 1e-10
    return ell[:, -1].reshape(2, 4), float(max(errors))


def learn(log):
    base = components()[0]
    like = np.exp(log - log.max(1, keepdims=True))
    w = base
    history = []
    for i in range(65):
        mass = like @ w
        history.append(float(np.log(mass).sum() + 32 * base @ np.log(w)))
        if i < 64:
            w = ((like * w / mass[:, None]).sum(0) + 32 * base) / (len(like) + 32)
    assert np.min(np.diff(history)) >= -1e-10
    return w, history


def prepare(folder):
    doc = b.fresh.read(source.timing.PATH)
    assert digest(doc) == source.TIMING
    starts = np.array([prior.components()[0], doc["fit"]["mixtures"]["prior_timing"]])
    ell, errors = zip(
        *(evidence(row, starts) for row in prior.records(folder, 0, 4)), strict=True
    )
    ell = np.stack(ell)
    assert ell.shape == (128, 2, 4)
    wa, ha = learn(ell[:, 0])
    wb, hb = learn(ell[:, 1])
    w = components()[0]
    onset = starts[[0, 1, 0, 1, 0, 1]]
    duration = np.stack([w, w, wa, wb, wb, wa])
    names = (
        "legacy",
        "prior_timing",
        "length_only",
        "length_timed",
        "length_cross",
        "length_reverse",
    )
    values = [
        run(row, onset, duration)[0][..., 1].sum(-1)
        for row in prior.records(folder, 4, 16)
    ]
    predictions = np.stack(values, axis=1).reshape(6, 3, 128, 64)
    for v, name in zip(predictions[:2], names[:2], strict=True):
        np.testing.assert_allclose(v, doc["predictions"][name], atol=1e-10, rtol=0)
    return {
        "runs": [1131, 1132],
        "source": source.TIMING,
        "training": len(ell),
        "logEvidence": ell.tolist(),
        "penalizedObjective": [ha, hb],
        "maxMixtureError": max(errors),
        "weights": dict(zip(names, duration.tolist(), strict=True)),
        "predictions": dict(zip(names[2:], predictions[2:].tolist(), strict=True)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare(parser.parse_args().folder)
    b.fresh.write(PATH, doc)
    print(digest(doc), doc["maxMixtureError"], doc["weights"])
