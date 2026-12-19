"""R2189–2190. Update the weight of confirmed evidence using later observations."""

import numpy as np
import rtm_carry_online_current_decay_score as previous
import torch

decay = previous.trial
model = decay.model
trial = decay.anchor.trial
mix = trial.mix
PATH = decay.PATH.with_name("rtm-autoresearch-2190-evidence.npz")
SOURCE = "c79b802324c20eaeea9d34f6ab7cdce8c685776f097b0ad6333958bb66ef24bc"
NAMES = ("ratio", "root", "minimum")


def posterior(tree, offset, steps, received, prior):
    """Marginalize unseen errors. No access to the original record or its label."""
    n = len(received)
    masses = np.zeros((3, n, 8, 64))
    counts = 2 ** np.searchsorted(steps, np.arange(64), side="right")
    starts = offset + counts.cumsum() - counts
    for seen, (left, right) in enumerate(zip(steps, [*steps[1:], 64], strict=True), 1):
        k = 1 << seen
        ids = np.arange(k)
        t = slice(left, right)
        log, p = tree[:, starts[t] + ids[:, None]]
        evidence = np.exp(log - log.max(axis=0))
        masks = (received[:, None] % k) ^ ids
        weight = prior.reshape(-1, k).sum(axis=0)[masks]
        hit = evidence * p
        clean = (masks[:, None, :] & (1 << np.arange(seen))[:, None]) == 0
        joint = np.stack([weight[:, None] * clean, weight[:, None] * ~clean])
        den = joint @ evidence
        assert den.min() > 0
        masses[0, :, :seen, t] = den[0] / den.sum(0)
        masses[1:, :, :seen, t] = (joint @ hit) / den
    return masses


def weights(u, lag, wrong):
    safe = np.clip(u, 1e-12, 1 - 1e-12)
    odds = safe / (1 - safe)
    initial = np.where(lag == 0, odds, 0.0).sum(-1, keepdims=True)
    use = (lag > 0) & ~wrong[..., None]
    ratio = np.minimum(1.0, odds / np.where(initial > 0, initial, 1.0))
    ratio = np.where(use, ratio, 1.0)
    return np.stack(
        (ratio, np.sqrt(ratio), np.minimum.accumulate(ratio, axis=-1)), axis=1
    )


def archive():
    assert model.sha(decay.PATH) == SOURCE
    with np.load(decay.PATH) as f:
        assert str(f["source"]) == decay.LOCK and tuple(f["modes"]) == decay.MODES
        assert tuple(f["policies"]) == decay.POLICIES
        return {k: f[k] for k in ("base", "lag", "forecast", "wrong")}


def prepare():
    saved = archive()
    base = saved["base"]
    q = saved["forecast"][:, 0]
    lag, wrong = saved["lag"], saved["wrong"]
    assert model.sha(decay.anchor.PATH) == decay.LOCK
    assert (
        model.sha(mix.tree.PATH) == mix.LOCK and model.sha(mix.PATH) == trial.old.LOCK
    )
    with (
        np.load(decay.anchor.PATH) as f,
        np.load(mix.tree.PATH) as g,
        np.load(mix.PATH) as ref,
    ):
        ix = [decay.anchor.NAMES.index(k) for k in decay.POLICIES]
        choices, flips, steps = f["choices"][ix], f["flips"], f["steps"]
        np.testing.assert_array_equal(
            lag, np.arange(64) - f["start"][ix, ..., None] - 2
        )
        np.testing.assert_array_equal(steps, g["steps"])
        tree, offsets, original = g["tree"], g["offsets"], g["original"]
        prior = mix.priors()[-1]
        np.testing.assert_array_equal(prior, ref["priors"][-1])
    u = np.zeros_like(q)
    errors = np.zeros((384, 2))
    for i, t in enumerate(steps):
        visible = original[i] ^ flips[i]
        prob, yes, no = posterior(tree, offsets[i], t, visible, prior)
        mixed = prob * yes + (1 - prob) * no
        seen = np.arange(64) >= t[:, None]
        errors[i, 0] = np.max(np.where(seen, abs(mixed - base[i, :, None]), 0.0))
        index = (np.arange(9), choices[:, i].clip(min=0))
        active = lag[:, i] >= 0
        u[:, i] = np.where(active, prob[index], 0.0)
        expected = np.where(wrong[:, i, :, None], no[index], yes[index])
        errors[i, 1] = abs(np.where(active, expected, base[i]) - q[:, i]).max()
    assert errors.max() < 1e-10
    w = weights(u, lag, wrong)
    pred = np.where(w == 1, q[:, None], base + w * (q[:, None] - base))
    assert (
        pred.shape == (2, 3, 384, 9, 64)
        and -1e-12 <= pred.min() <= pred.max() <= 1 + 1e-12
    )
    for a in (u, w, pred):
        for v in a.reshape(-1, 384, 9, 64):
            assert trial.inputs.twin.prior.prefix.audit(v, steps, flips)[1] < 1e-10
    return {
        "source": np.array(SOURCE),
        "names": np.array(NAMES),
        "u": u,
        "errors": errors,
        "forecast": pred,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
