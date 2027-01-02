"""R2376–2378. Smooth earlier delivery errors using only records available at review."""

import numpy as np
import rtm_carry_online_current_verified as verified
import torch

mix, old, model = verified.mix, verified.old, verified.model
PATH = verified.PATH.with_name("rtm-autoresearch-2378-recall.npz")


def conditional(mass, p, errors, bit):
    """Eight or fewer earlier replies. Rows of errors are candidate observed prefixes."""
    assert np.isfinite(mass).all() and mass.min() >= 0
    weights = mass / mass.sum(-1, keepdims=True)
    branches = (
        np.stack([(errors & bit) == 0, (errors & bit) != 0], axis=1)
        * weights[:, None, :]
    )
    prob = branches.sum(-1)
    assert prob.min() > 0
    prediction = (branches @ p) / prob
    base = weights @ p
    e = prob[:, 1]
    value = e * (1 - e) * (prediction[:, 1] - prediction[:, 0]) ** 2
    reduction = base * (1 - base) - (prob * prediction * (1 - prediction)).sum(-1)
    checks = np.array(
        [abs(base - (prob * prediction).sum(-1)).max(), abs(value - reduction).max()]
    )
    assert checks.max() < 1e-12
    return np.column_stack([e, prediction, value]), checks


def prefix(tree, prior, offset, steps, received):
    """Only the observed low-order bits index an original-response likelihood."""
    assert len(steps) == 8 and (np.diff(steps) > 0).all()
    counts = 2 ** np.searchsorted(steps, np.arange(64), side="right")
    starts = offset + counts.cumsum() - counts
    out = np.zeros((len(received), 4, 4, 4))
    audit = []
    for t, step in enumerate(steps[:4]):
        n = 2 ** (t + 1)
        ids = np.arange(n)
        log, p = tree[:, starts[step] + ids]
        err = ids[:, None] ^ ids
        mass = prior.reshape(-1, n).sum(0)[err] * np.exp(log - log.max())
        for j in range(t + 1):
            row, checks = conditional(mass, p, err, 1 << j)
            out[:, t, j] = row[received % n]
            audit.append(checks)
    return out, np.max(audit, axis=0)


def apply(base, q, steps, stop, which):
    assert stop.shape == which.shape == base.shape[:-1] and q.shape == (9, *base.shape)
    assert ((0 <= which) & (which <= stop) & (stop < 4)).all()
    h, p = np.indices(stop.shape)
    when = steps[h, stop]
    pred = np.where(np.arange(64) >= when[..., None] + 2, q[which + 1, h, p], base)
    return pred, when


def prepare():
    assert model.sha(old.PATH) == verified.inputs.timeline.SOURCE
    assert model.sha(mix.PATH) == old.LOCK and model.sha(mix.tree.PATH) == mix.LOCK
    with np.load(old.PATH) as f, np.load(mix.PATH) as g, np.load(mix.tree.PATH) as h:
        old.verify(f)
        steps, flips, original = f["steps"], f["flips"], f["original"]
        tree, offsets = h["tree"], h["offsets"]
        main, prior = g["predictions"][-1], mix.priors()[-1]
        np.testing.assert_array_equal(offsets, g["offsets"])
        expected = f["forecast"][-1]
    grids = []
    errors = []
    for i, (s, mask, bits) in enumerate(zip(steps, flips, original, strict=True)):
        values, checks = prefix(tree, prior, offsets[i], s, bits ^ mask)
        base, branches = verified.paths(tree, main, offsets[i], s, bits, mask, prior)
        np.testing.assert_array_equal(base, expected[i])
        q = np.broadcast_to(base, (9, *base.shape)).copy()
        for j in range(4):
            q[j + 1] = verified.delayed(
                base,
                branches,
                np.full((1, len(mask)), j),
                np.full((1, len(mask)), s[j]),
            )[1, 0]
        worst = np.zeros(4)
        for t in range(4):
            for j in range(t + 1):
                e, p0, p1, v = values[:, t, j].T
                by_branch = np.where((mask >> j) & 1, p1, p0)
                predicted, _ = apply(
                    base[None],
                    q[:, None],
                    s[None],
                    np.full((1, len(mask)), t),
                    np.full((1, len(mask)), j),
                )
                exact = verified.delayed(
                    base,
                    branches,
                    np.full((1, len(mask)), j),
                    np.full((1, len(mask)), s[t]),
                )[1]
                worst = np.maximum(
                    worst,
                    [
                        abs((1 - e) * p0 + e * p1 - base[:, s[t]]).max(),
                        abs(by_branch - branches[1, :, j, s[t]]).max(),
                        abs(predicted - exact).max(),
                        abs(v - e * (1 - e) * (p1 - p0) ** 2).max(),
                    ],
                )
        errors.append(np.r_[checks, worst])
        grids.append(values)
    assert np.max(errors) < 1e-12
    grid = np.stack(grids)
    for t in range(4):
        ids = (np.arange(len(flips))[:, None] * 16 + flips % (2 ** (t + 1))).ravel()
        _, ix, inv = np.unique(ids, return_index=True, return_inverse=True)
        x = grid[:, :, t].reshape(len(ids), -1)
        np.testing.assert_array_equal(x, x[ix][inv.ravel()])
    print(np.max(errors, axis=0), flush=True)
    return {
        "source": np.array(mix.LOCK),
        "mixture": np.array(old.LOCK),
        "steps": steps,
        "flips": flips,
        "errors": np.stack(errors),
        "grid": grid,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
