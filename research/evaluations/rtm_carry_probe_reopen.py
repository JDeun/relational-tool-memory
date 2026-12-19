"""R1873. Reconsider one possibly inverted check using later observations only."""

import numpy as np
import rtm_carry_probe_return as source
import torch

trial = source.trial
PATH = source.PATH.with_name("rtm-autoresearch-1873-reopen.npz")
NAMES = ("update", "first", "max", "keep", "mask", "fixed")


def path(args, bits, j=None, mask=False):
    evidence = []

    def answer(i, slot):
        if j is not None and (i > j or (mask and i == j)):
            return None
        return int(bits[i, slot])

    _, c, choices = trial.trace(
        *args[:4], answer, args[4], "tool", 0.05, evidence=evidence
    )
    assert np.min(evidence) > 0
    return c, np.asarray(choices), np.log(evidence)


def predict(p, q, u):
    w = 0.1 / (0.1 + 0.8 * u)
    rate = np.stack(
        (
            w,
            np.full_like(w, w[0]),
            np.maximum.accumulate(w),
            np.zeros_like(w),
            np.ones_like(w),
            np.full_like(w, 0.2),
        )
    )
    return p + rate * (q - p)


def replay(args, bits, ref, masked, actions, audit):
    orig, picks, log = path(args, bits)
    np.testing.assert_array_equal(orig, ref)
    np.testing.assert_array_equal(picks, actions)
    p = orig[..., 1].sum(-1)
    q = masked[..., 1].sum(-1)
    probs = np.full((2, len(p)), 0.5)
    pred = np.broadcast_to(p, (2, len(NAMES), len(p))).copy()
    for j, t in enumerate(args[3]):
        end = args[3][j + 1] if j < 7 else len(p)
        segment = slice(t, end)
        flip = bits.copy()
        flip[j, picks[j]] = 1 - flip[j, picks[j]]
        blank, b, zero = path(args, bits, j, True)
        alt, h, other = path(args, flip, j)
        np.testing.assert_array_equal(blank[segment], masked[segment])
        for v, a in ((blank, b), (alt, h)):
            np.testing.assert_array_equal(v[:t], orig[:t])
            np.testing.assert_array_equal(a[: j + 1], picks[: j + 1])
        # All factors before this check cancel, including earlier replies.
        for k, (v, z) in enumerate(((orig, log), (alt, other))):
            u = np.exp(np.cumsum(z[segment] - zero[segment]))
            assert u.min() >= 0.05 - 1e-11 and u.max() <= 0.95 + 1e-11
            probs[k, segment] = u
            pred[k, :, segment] = predict(v[segment, ..., 1].sum(-1), q[segment], u)
        a, c = probs[:, segment]
        np.testing.assert_allclose(a + c, 1, atol=1e-11, rtol=0)
        np.testing.assert_allclose(
            a[:, None, None] * orig[segment] + c[:, None, None] * alt[segment],
            blank[segment],
            atol=1e-11,
            rtol=0,
        )
        for k, u in enumerate((a, c)):
            direct = (
                0.9 * u * pred[k, 3, segment] + 0.1 * (1 - u) * pred[1 - k, 3, segment]
            ) / (0.1 + 0.8 * u)
            np.testing.assert_allclose(pred[k, 0, segment], direct, rtol=0, atol=1e-11)
        if audit:
            restored = 1 - flip
            ids = np.arange(j + 1)
            restored[ids, picks[: j + 1]] = bits[ids, picks[: j + 1]]
            back, _, weights = path(args, restored, j)
            np.testing.assert_array_equal(back[:end], orig[:end])
            np.testing.assert_array_equal(weights[:end], log[:end])
    return pred, probs


def prepare():
    rows, weights, steps = [], [], []
    for g, args, bits, ref, masked, actions in source.histories():
        p, u = replay(args, bits, ref, masked, actions, g % 32 == 0)
        rows.append(p)
        weights.append(u)
        steps.append(args[3])
    return {
        "source": np.array(source.LOCK),
        "names": np.array(NAMES),
        "steps": np.stack(steps),
        "p": np.stack(rows, axis=2),
        "u": np.stack(weights, axis=1),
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
    print(trial.b.decoder.sha256_file(PATH))
