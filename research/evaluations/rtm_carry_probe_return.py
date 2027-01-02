"""R1867. Probability that a regime active at the most recent check has ended."""

import numpy as np
import rtm_carry_probe_fork_score as study
import torch

trial = study.fork.trial
PATH = trial.PATH.with_name("rtm-autoresearch-1867-return.npz")
LOCK = "d016add4d468fac8745551148393aff20a5356f210ecba7a22c925b71f550d0e"
NAMES = ("keep", "changeEnded", "faultEnded", "eitherEnded", "age", "mask")


class Tracker:
    def __init__(self, n):
        self.tagged = np.zeros((2, n))
        self.last = 0
        self.probs = []

    def __call__(self, t, check, update, ending):
        assert len(self.probs) == t
        if check:
            self.last = t
            self.tagged.fill(0)
        # Before moving the posterior to t+1, only earlier exits count.
        self.tagged *= update
        self.probs.append(self.tagged.sum(-1))
        # Column i entered just after i and was active at last iff i < last.
        self.tagged += ending[:, : self.last].sum(axis=1)


def replay(args, bits):
    track = Tracker(len(args[0]))

    def read(j, slot):
        return int(bits[j, slot])

    _, c, choices = trial.trace(
        *args[:4], read, args[4], "tool", 0.05, track_return=track
    )
    q = np.stack(track.probs)
    assert q.min() >= 0 and (q.sum(-1) <= c[:, 0].sum(-1) + 1e-12).all()
    return c, choices, q


def histories():
    sha = trial.b.decoder.sha256_file
    assert (
        sha(study.fork.PATH) == LOCK
        and sha(trial.source.study.PATH) == trial.source.LOCK
    )
    with (
        np.load(study.fork.PATH, allow_pickle=False) as ref,
        np.load(trial.source.study.PATH, allow_pickle=False) as raw,
    ):
        steps, bits = raw["steps"], raw["bits"]
        np.testing.assert_array_equal(steps, ref["steps"])
        full, blank = ref["law"][[0, -1]]
        actions = ref["choices"][0]
    data, _ = trial.trial.timing.read()
    weights = trial.b.decoder.RevisionWeights.load(trial.b.decoder.plan.WEIGHTS)
    hazard = trial.trial.timing.source.prior.hazards(np.array([data["mixtures"][4]]))[0]
    g = 0
    for i, v, entry, flags in trial.factors.history.entries(4, 16):
        assert data["sets"][i]["version"] == v
        for initial, rows, ledger in trial.factors.history.states.initial_states(
            weights, entry, i, flags, 2
        ):
            state = trial.factors.history.states.state(initial)
            np.testing.assert_array_equal(sorted(ledger), steps[g])
            args = (
                (state.fixed + state.waiting).numpy(),
                state.entry.sum(0)[0].numpy(),
                rows,
                steps[g],
                hazard,
            )
            yield g, args, bits[g], full[g], blank[g], actions[g]
            g += 1
        print(v, g, flush=True)
    assert g == 384


def prepare():
    out, steps, full, blank = [], [], [], []
    for g, args, bits, ref, masked, actions in histories():
        c, picks, q = replay(args, bits)
        np.testing.assert_array_equal(c, ref)
        np.testing.assert_array_equal(picks, actions)
        if g % 32 == 0:
            other = 1 - bits
            j = np.arange(4)
            other[j, actions[:4]] = bits[j, actions[:4]]
            upto = args[3][4]
            np.testing.assert_array_equal(replay(args, other)[2][:upto], q[:upto])
        out.append(q)
        steps.append(args[3])
        full.append(ref)
        blank.append(masked)
    steps, full, blank = map(np.stack, (steps, full, blank))
    q = np.stack(out)
    _, lag = study.windows(steps)
    assert not q[lag <= 0].any() and q.shape == (384, 64, 2)
    age = 1.0 - np.exp2(-np.maximum(lag, 0) / 8.0)
    rates = np.stack(
        [
            np.zeros_like(age),
            q[..., 0],
            q[..., 1],
            q.sum(-1),
            age,
            (lag > 0).astype(float),
        ]
    )
    p, r = [v[..., 1].sum(-1) for v in (full, blank)]
    predictions = p + rates * (r - p)
    for z in predictions:
        np.testing.assert_array_equal(z[lag <= 0], p[lag <= 0])
    return {
        "source": np.array(LOCK),
        "steps": steps,
        "names": np.array(NAMES),
        "rates": rates,
        "p": predictions,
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
    print(trial.b.decoder.sha256_file(PATH), doc["rates"].mean((1, 2)))
