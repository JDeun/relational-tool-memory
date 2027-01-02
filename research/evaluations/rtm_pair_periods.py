"""R877. Estimate source trust from two calibration periods and three noisy notices."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_recent as recent
import rtm_pair_symmetric_score as audit
import torch

b, ROOT, signed = audit.b, audit.ROOT, audit.signed
trial = recent.trial
WORLDS = tuple(trial.task.WORLDS.values())
PAST, CURRENT = [trial.calibration(n, trial.rates("verified")) for n in (64, 16)]
JOINT = recent.joint(PAST, CURRENT, 0.25)
OLD = recent.decay.switch(PAST, 0.25)
SEED = 87701


def sample(rng, truth):
    old = int(rng.integers(2))
    changed = bool(rng.random() < 0.25)
    new = old ^ int(changed)
    copy, error = WORLDS[new]
    past = int(rng.binomial(64, WORLDS[old][1]))
    current = int(rng.binomial(16, error))
    copied = bool(rng.random() < copy)
    mistakes = rng.random(1 if copied else 3) < error
    signals = np.broadcast_to(mistakes, (3,)) ^ bool(truth)
    return (past, current, signals.astype(int).tolist()), (old, changed, copied)


def marginal(raw, position):
    # Other record, inspected record, outcome when position=0.
    assert position in (0, 1) and raw.shape[-1] == 8
    return 2 * raw.reshape(*raw.shape[:-1], 2, 2, 2).sum(-3 + position)


def block(mass, worlds, signal):
    weights = worlds[:, None] * signal
    joint = mass[..., None, :, :] * weights[..., None]
    law = joint / joint.sum((-3, -2, -1), keepdims=True)
    return law.reshape(*mass.shape[:-2], 8) / 2


def states(mass, past, current, bits):
    signal = np.stack([trial.repeated.law(bits, *v) for v in WORLDS])
    past_likelihood = PAST[:, past]
    old = 0.75 * past_likelihood + 0.25 * past_likelihood[::-1]
    return np.concatenate([block(mass, old, signal), block(mass, old * CURRENT[:, current], signal)], axis=-1)


def reference(mass, past, current, bits, rate=0.25):
    # R876 binary mixture, evaluated separately from the joint embedding.
    law = np.stack([trial.repeated.law(bits, *v) for v in WORLDS])
    table = JOINT if rate == 0.25 else recent.joint(PAST, CURRENT, rate)
    r = mass[..., 1, :].sum(-1)
    off, on = np.moveaxis(mass[..., 1] / mass.sum(-1), -1, 0)
    return np.stack(
        [
            off + (on - off) * trial.repeated.posterior(r, weights @ law)
            for weights in (OLD[:, past], table[:, past * 17 + current])
        ],
        -1,
    )


def build(x, seed=SEED):
    assert x.shape == (12, 32, 8, 16)
    rng = np.random.Generator(np.random.PCG64(seed))
    flags = 2 * x[..., [10, 11, 14, 15]].sum(-1)
    truth = flags[..., 0] > 0.5
    np.testing.assert_allclose(flags, np.broadcast_to(truth[..., None], flags.shape), rtol=0, atol=1e-12)
    assert np.all(truth.sum(-1) == 16)
    states_out = np.empty_like(x)
    draws = []
    max_error = 0.0
    for i, g in np.ndindex(truth.shape):
        obs, latent = sample(rng, truth[i, g])
        raw = x[i, g, :, :8]
        mass = marginal(raw, 0)
        swapped = raw.reshape(8, 2, 2, 2).swapaxes(-2, -3).reshape(8, 8)
        np.testing.assert_array_equal(mass, marginal(swapped, 1))
        value = states(mass, *obs)
        est = 2 * value.reshape(8, 2, 4, 2)[..., 1].sum(-1)
        max_error = max(max_error, float(np.abs(est - reference(mass, *obs)).max()))
        counter = states(mass, obs[0], (obs[1] + 1) % 17, obs[2])
        np.testing.assert_array_equal(counter[:, :8], value[:, :8])
        np.testing.assert_array_equal(states(mass, *obs), value)
        np.testing.assert_allclose(value.reshape(8, 2, 8).sum(-1), 0.5, rtol=0, atol=1e-12)
        states_out[i, g] = value
        draws.append({"set": i, "group": g, "observed": obs, "simulation": latent})
    assert max_error <= 1e-12
    return states_out, draws, max_error


def prepare(s, key):
    source, rows = audit.prepare(s)
    assert source == b.fresh.read(ROOT / "rtm-autoresearch-868-inputs.json.gz")
    raw = np.asarray([r["x"] for r in source["sets"]])
    data, draws, error = build(raw)
    sets = [r | {"x": x.tolist()} for r, x in zip(source["sets"], data, strict=True)]
    result = source | {"sets": sets, "trial": 877}
    manifest = {
        "seed": SEED,
        "rng": "NumPy PCG64",
        "numpy": np.__version__,
        "priorInputs": signed.digest(source),
        "r848Commitment": key,
        "inputDigest": signed.digest(result),
        "maxDirectError": error,
        "draws": draws,
    }
    assert all(set(r) == {"x", "version"} for r in sets[4:])
    return result, manifest, rows


def main(args):
    s, key = signed.published()
    source, manifest, rows = prepare(s, key)
    if args.output:
        b.fresh.write(args.output, source)
        b.fresh.write(args.output.with_name("r877-manifest.json.gz"), manifest)
        print(manifest["inputDigest"], manifest["maxDirectError"])
        return
    saved = b.fresh.read(ROOT / "rtm-autoresearch-877-manifest.json.gz")
    assert signed.digest(saved) == signed.digest(manifest | {"numpy": saved["numpy"]})
    assert source == b.fresh.read(ROOT / "rtm-autoresearch-877-inputs.json.gz")
    paths = args.proofs or [ROOT / f"rtm-autoresearch-877-{m}.json.gz" for m in audit.score.trial.MODELS]
    report = audit.evaluate(paths, source, rows, s, key, 877)
    b.decoder.print_report(report | {"simulated": True, "manifest": signed.digest(saved)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    p.add_argument("--proofs", type=Path, nargs=2)
    torch.set_num_threads(1)
    main(p.parse_args())
