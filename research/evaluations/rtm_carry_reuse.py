"""R1575. Validate learned writes only against observations arriving after them."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_corners as trial
import torch

b, root, prior = trial.b, trial.root, trial.prior
state = trial.intervals.state
PATH = root / "rtm-autoresearch-1575-reuse.json.gz"
NAMES = ("adaptive", "short", "full_or_off", "opposite", "lag", "half")
TOL = 1e-10


def single(dist, s):
    # P(C_{t-j}=c | observations through t), for the two temporary causes.
    mass = dist.sum(-1) @ trial.BITS
    assert mass.min() >= 0 and mass.sum(1).max() <= 1 + 1e-12
    z = np.log1p((mass[None] * np.expm1(trial.recent(s))).sum(-2))
    ratio = np.zeros_like(z)
    for j in range(1, 4):
        ratio[:, j:, j] = z[:, j:, j] - z[:, :-j, 0]
    return ratio


def evaluate(row, s):
    dist = trial.compress(row)
    masks = trial.corners(dist, s)
    credit = single(dist, s)
    accept = credit > TOL
    accept[..., 0] = True
    code = accept @ (1 << np.arange(4))
    short = np.take_along_axis(masks, code[..., None], axis=-1)[..., 0]
    all_scores = np.concatenate([np.zeros_like(s[:1]), s])
    obs = np.empty(all_scores.shape[:2])
    posterior = state.kernel(row, all_scores, observation_out=obs)[2][..., 1].sum(-1)
    assert obs.min() > 0 and np.isfinite(obs).all()
    np.testing.assert_allclose(
        masks[..., 0], np.broadcast_to(posterior[0], short.shape), rtol=0, atol=1e-12
    )
    logratio = np.log(obs[1:] / obs[:1]).cumsum(-1)
    choose = logratio > TOL
    lag = np.zeros_like(choose)
    lag[:, 1:] = choose[:, :-1]
    full = posterior[1:]
    pred = np.stack(
        [
            np.where(choose, full, short),
            short,
            np.where(choose, full, posterior[0]),
            np.where(choose, short, full),
            np.where(lag, full, short),
            (short + full) / 2,
        ],
        axis=1,
    )
    return pred, full, choose, code, logratio


def usage(choose):
    prior = np.maximum.accumulate(choose, axis=-1)
    stop = choose[..., :-1] & ~choose[..., 1:]
    resume = prior[..., :-1] & ~choose[..., :-1] & choose[..., 1:]
    assert (resume.sum(-1) <= stop.sum(-1)).all()
    return {
        "uses": choose.sum(-1).tolist(),
        "stop": stop.sum(-1).tolist(),
        "resume": resume.sum(-1).tolist(),
        "resumedHistories": int(resume.any(-1).sum()),
    }


def prepare(folder):
    data, manifest, _, signals, expected, hashes = trial.raw.inputs()
    s = np.stack(list(signals.values())).reshape(len(signals), 12, 32, 64, 3)
    start = perf_counter()
    z = np.empty((*s.shape[:-2], len(NAMES), 64))
    flags = np.empty(s.shape[:-1], dtype=bool)
    codes = np.empty(flags.shape, dtype=np.uint8)
    ratios = np.empty(flags.shape)
    errors = np.zeros(len(s))
    ref = np.stack([np.asarray(expected[m]) for m in signals]).reshape(flags.shape)
    for i, entry in enumerate(data["sets"][4:]):
        v = entry["version"]
        factors = state.factors.load(folder, v)
        assert state.factors.digest(factors) == manifest["versions"][str(v)]["factors"]
        for g, row in enumerate(zip(*factors, strict=True)):
            p, full, flags[:, i, g], codes[:, i, g], ratios[:, i, g] = evaluate(
                row, s[:, i, g]
            )
            errors = np.maximum(errors, np.abs(full - ref[:, i, g]).max(-1))
            z[:, i, g] = p
        print(v, flush=True)
    assert errors.max() <= 1e-12 and z.min() >= 0 and z.max() <= 1
    out = {}
    shape = trial.raw.replay.shape
    for j, m in enumerate(signals):
        choose = flags[j].reshape(shape)
        out[m] = {
            "predictions": {
                k: z[j, :, :, h, :].reshape(shape).tolist() for h, k in enumerate(NAMES)
            },
            "logRatio": ratios[j].reshape(shape).tolist(),
            "masks": codes[j].reshape(shape).tolist(),
            "usage": usage(choose),
            "fullError": float(errors[j]),
        }
    print("seconds", perf_counter() - start, flush=True)
    return {"run": 1575, "proofs": hashes, "models": out, "parent": trial.raw.LOCK}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare(parser.parse_args().folder)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(
        prior.digest(doc),
        {
            m: (d["fullError"], d["usage"]["resumedHistories"])
            for m, d in doc["models"].items()
        },
    )
