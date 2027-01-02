"""R1828. Act on delivered records before exposing either fault location or tool target."""

import numpy as np
import rtm_trust_analog_verify as trial
import torch

mem, exp = trial.mem, trial.exp
RULES = ("weighted", "unlikely", "influence", "nearest")
PATH = mem.data.root / "rtm-autoresearch-1828-choices.npz"


def odds(shown, m):
    assert shown.shape == m.shape and shown.shape[-1] == 7
    assert np.isin(shown, [0, 1]).all() and 0 <= m.min() <= m.max() <= 1
    prob = np.where(shown, m, 1 - m).clip(1e-6, 1 - 1e-6)
    o = (1 - prob) / prob
    return o / o.sum(-1, keepdims=True)


def choose(r, current, alternatives, variance):
    # Each column is a hypothetical toggle of a *displayed* bit.
    # No clean score, fault index or probe result is separately identified.
    diff = (alternatives - current[..., None]) ** 2 * variance[..., None]
    assert diff.shape == r.shape and np.isfinite(diff).all()
    return np.stack(
        [
            (r * diff).argmax(-1),
            r.argmax(-1),
            diff.argmax(-1),
            np.zeros(r.shape[:-1], int),
        ]
    ).astype(np.uint8)


def strengths(s, cap):
    return np.minimum(2 * torch.from_numpy(s).sigmoid().numpy(), cap.ravel())


def select(s, r, pair, e):
    _, u, c, cap = mem.proj.components(*pair, e)
    var = (c * u**2).sum(0).ravel()
    h = strengths(s, cap)
    assert h.shape == (29, len(var))
    choices = []
    for i in range(7):
        choices.append(choose(r[i], h[1 + i], h[trial.NEXT[i]].T, var))
    return np.stack(choices, 1)


def observations(train, y, idx):
    # Experiment harness. Only the likelihood vector enters the choice rule.
    m = train[0][2, ..., 1::2].sum(-1).ravel()[idx]
    shown = np.logical_xor(y[idx].astype(bool), trial.MASKS[1:8, None, :])
    return np.stack([odds(row, m) for row in shown])


def prepare(lock):
    sha = mem.data.seal.sha
    assert (
        sha(trial.PATH) == lock
        and sha(trial.prior.PATH) == trial.LOCK
        and sha(mem.PATH) == exp.LOCK
    )
    rows, y = mem.inputs()
    doc = {
        "source": np.array(lock),
        "arms": np.array(trial.ARMS),
        "rules": np.array(RULES),
    }
    with (
        np.load(mem.PATH, allow_pickle=False) as bank,
        np.load(trial.PATH, allow_pickle=False) as raw,
        np.load(trial.prior.PATH, allow_pickle=False) as original,
    ):
        assert tuple(raw["names"]) == trial.ARMS and str(raw["source"]) == trial.LOCK
        np.testing.assert_array_equal(raw["masks"], trial.MASKS)
        np.testing.assert_array_equal(raw["next"], trial.NEXT)
        np.testing.assert_array_equal(raw["ordinary"], [6, 248320, 0])
        for key in mem.study.KEYS:
            assert raw[key + "Checks"].max() < 1e-8
            idx = bank[key + "Index"]
            r = observations(rows["train"], y, idx)
            values = raw[key]
            for j, k in enumerate(trial.ARMS):
                np.testing.assert_array_equal(
                    values[j, 0], original[key + "Score"][exp.NAMES.index(k)]
                )
            np.testing.assert_array_equal(
                values[0, 1], original[key + "Score"][exp.NAMES.index("damaged")]
            )
            doc[key] = np.stack(
                [
                    np.stack([select(s, r, rows[key], e) for s in values])
                    for e in mem.proj.RATES
                ]
            )
            assert doc[key].shape == (3, 6, 4, 7, 1792) and doc[key].max() < 7
            for j in (1, 3):
                a = doc[key][:, :, j]
                np.testing.assert_array_equal(a, np.broadcast_to(a[0, 0], a.shape))
    return doc


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    mem.data.pairs.base.save(prepare(sys.argv[1]), PATH)
