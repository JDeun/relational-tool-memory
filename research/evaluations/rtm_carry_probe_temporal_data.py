"""R1881. Construct latest-check counterfactuals in the four training domains only."""

import numpy as np
import rtm_carry_probe_relative as source
import torch

trial = source.earlier.score.study.trial
timing = trial.trial.timing
PATH = source.PATH.with_name("rtm-autoresearch-1881-temporal-data.npz")


def trace(args, ledger, error):
    evidence = []
    steps = args[3]

    def read(j, slot):
        assert slot == 0
        return ledger.get(steps[j])

    a, x, selected = trial.trace(
        *args[:4], read, args[4], "same", error, evidence=evidence
    )
    assert selected == [0] * 8 and np.min(evidence) > 0
    return a, x, np.log(evidence)


def pairs(args, ledger, *, replay=trace):
    steps = args[3]
    _, orig, ef = replay(args, ledger, 0.05)
    raw = np.stack([orig, orig])
    m = orig.copy()
    u = np.full((2, 64), 0.5)
    for j, t in enumerate(steps):
        end = steps[j + 1] if j < 7 else 64
        sl = slice(t, end)
        prefix = {s: v for s, v in ledger.items() if s < t}
        _, blank, em = replay(args, prefix, 0.05)
        _, other, eo = replay(args, prefix | {t: 1 - ledger[t]}, 0.05)
        np.testing.assert_array_equal(orig[:t], other[:t])
        np.testing.assert_array_equal(orig[:t], blank[:t])
        raw[1, sl] = other[sl]
        m[sl] = blank[sl]
        u[:, sl] = np.exp(np.cumsum(np.stack([ef[sl], eo[sl]]) - em[sl], axis=1))
    np.testing.assert_allclose(u.sum(0), 1.0, atol=1e-11, rtol=0)
    np.testing.assert_allclose((raw * u[..., None, None]).sum(0), m, atol=1e-11, rtol=0)
    return raw, m, u


def prepare():
    data, _ = timing.read()
    weights = trial.b.decoder.RevisionWeights.load(trial.b.decoder.plan.WEIGHTS)
    records = []
    times = []
    for i, v, entry, flags in trial.factors.history.entries(0, 4):
        r = data["sets"][i]
        assert r["version"] == v and "y" in r
        hazard = timing.source.prior.hazards(np.array([data["mixtures"][i]]))[0]
        for j, (initial, rows, ledger) in enumerate(
            trial.factors.history.states.initial_states(weights, entry, i, flags, 2)
        ):
            state = trial.factors.history.states.state(initial)
            steps = sorted(ledger)
            args = (
                (state.fixed + state.waiting).numpy(),
                state.entry.sum(0)[0].numpy(),
                rows,
                steps,
                hazard,
            )
            before, after, _ = trace(args, ledger, 0.01)
            for key, val in (("before", before), ("x", after)):
                np.testing.assert_allclose(val, r[key][j], atol=1e-10, rtol=0)
            records.append(pairs(args, ledger))
            times.append(steps)
        print(v, len(records), flush=True)
    raw, m, u = map(np.stack, zip(*records, strict=True))
    _, lag = source.earlier.score.study.source.study.windows(np.asarray(times))
    assert raw.shape == (128, 2, 64, 3, 2)
    return {
        "source": np.array(timing.TRAIN),
        "raw": raw.swapaxes(0, 1),
        "m": m,
        "u": u.swapaxes(0, 1),
        "lag": lag,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(trial.b.decoder.sha256_file(PATH), (doc["lag"] > 0).sum())
