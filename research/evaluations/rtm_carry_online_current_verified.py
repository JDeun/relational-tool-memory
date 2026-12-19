"""R2155–2156. Condition a transmission prefix on one delayed, trusted bit."""

import numpy as np
import rtm_carry_online_current_utility_score as score
import torch

run = score.run
model = run.model
inputs = run.data.inputs
old = inputs.old
mix = old.mix
PATH = run.PATH.with_name("rtm-autoresearch-2156-verified.npz")
DECISIONS = "3ad249ac31f0e2b20441cb1c6ebfb5984f87f53bffe0184040a69975c6c59a7b"


def paths(tree, main, offset, steps, original, flips, prior):
    """Enumerate latent replies only up to the current request."""
    counts = 2 ** np.searchsorted(steps, np.arange(64), side="right")
    starts = offset + counts.cumsum() - counts
    received = original ^ flips
    base = main[starts + received[:, None] % counts]
    out = np.broadcast_to(base[:, None, :], (2, len(flips), 8, 64)).copy()
    for seen, (left, right) in enumerate(zip(steps, [*steps[1:], 64], strict=True), 1):
        t = slice(left, right)
        k = 1 << seen
        ids = np.arange(k)
        lookup = starts[t] + ids[:, None]
        log, p = tree[:, lookup]
        mass = np.exp(log - log.max(axis=0))
        r = received % k
        errors = r[:, None] ^ ids
        weights = prior.reshape(-1, k).sum(0)[errors]
        hit = mass * p
        assert np.max(abs(weights @ hit / (weights @ mass) - base[:, t])) < 1e-12
        for j in range(seen):
            bit = 1 << j
            # At verification we learn exactly this error bit, even when zero.
            revealed = flips & bit
            keep = weights * ((errors & bit) == revealed[:, None])
            den = keep @ mass
            assert den.min() > 0
            out[0, :, j, t] = main[lookup[r ^ revealed]]
            out[1, :, j, t] = (keep @ hit) / den
    return base, out


def delayed(base, branches, choices, start):
    applied = (choices >= 0)[..., None] & (np.arange(64) >= start[..., None] + 2)
    selected = branches[:, np.arange(len(base)), choices.clip(min=0)]
    return np.where(applied, selected, base)


def decisions():
    assert model.sha(run.PATH) == DECISIONS
    with np.load(run.PATH) as f:
        assert tuple(f["names"]) == run.NAMES
        return {
            k: f[k]
            for k in ("steps", "flips", "choices", "start", "arrived", "repaired")
        }


def replay(data, source):
    assert model.sha(old.PATH) == inputs.timeline.SOURCE
    assert model.sha(mix.PATH) == old.LOCK and model.sha(mix.tree.PATH) == mix.LOCK
    with np.load(old.PATH) as f, np.load(mix.PATH) as g, np.load(mix.tree.PATH) as h:
        old.verify(f)
        for k in ("steps", "flips"):
            np.testing.assert_array_equal(data[k], f[k])
        saved = {k: f[k] for k in ("steps", "slots")}
        original, expected = f["original"], f["forecast"][-1]
        tree, offsets = h["tree"], h["offsets"]
        main, prior = g["predictions"][-1], mix.priors()[-1]
        np.testing.assert_array_equal(offsets, g["offsets"])
    pred = np.empty((2, len(data["choices"]), 384, 9, 64))
    errors = []
    for i, (args, slots, bits) in enumerate(inputs.timeline.held_rows(saved)):
        spec = tree, main, offsets[i], args[3], original[i]
        np.testing.assert_array_equal(bits, mix.MASKS[original[i]])
        base, branches = paths(*spec, data["flips"][i], prior)
        np.testing.assert_array_equal(base, expected[i])
        pred[:, :, i] = delayed(
            base, branches, data["choices"][:, i], data["start"][:, i]
        )
        if i % 32 == 0:
            probes = np.array([0, 1, 8, 128, 9, 129])
            _, check = paths(*spec, probes, prior)
            for row, mask in enumerate(probes):
                for j in (0, 3, 7):
                    seq, _ = inputs.twin.exact.filter_path(
                        args, slots, bits ^ mix.MASKS[mask], verified=(j, int(bits[j]))
                    )
                    errors.append(abs(seq[1] - check[1, row, j]).max())
    assert len(errors) == 216 and max(errors) < 1e-9
    assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
    due = data["start"][..., None] + 2
    for version in pred:
        assert np.all((version == expected) | (np.arange(64) >= due))
        for q in version:
            assert (
                inputs.twin.prior.prefix.audit(q, data["steps"], data["flips"])[1]
                < 1e-10
            )
    return {"source": np.array(source), "forecast": pred, "errors": np.array(errors)}


def prepare():
    return replay(decisions(), DECISIONS)


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
