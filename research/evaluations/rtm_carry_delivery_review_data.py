"""R1911. Train-only counterfactual costs and observation-only per-record features."""

import numpy as np
import rtm_carry_delivery_review_score as review
import rtm_carry_delivery_training_receipts as receipts
import torch

run = review.run
study = review.study
tree = study.tree
TRAIN = "3f82829c765bff64a1abb278db5b3b6dd52231cfb291b68aa0eed749a63cec04"
HELD = "bbe9a16306cf87f3cec133db27d439017d3475421fad7cc69fd63466462fd942"
PATH = tree.PATH.with_name("rtm-autoresearch-1911-review-data.npz")


def snapshot(values, j):
    # Distribution of delivery bit j given only the first j+1 observations.
    k = 2 ** (j + 1)
    log, p = values
    assert p.shape == (k,)
    prob = run.priors()[-1]
    h = run.kernel(prob[None, :] * (run.MASKS[:, j] == np.arange(2)[:, None]), k)
    mass = np.exp(log - log.max())
    den = h @ mass
    conditional = (h @ (mass * p)) / den
    z = den[1] / den.sum(0)
    mixed = (conditional * den).sum(0) / den.sum(0)
    return np.stack(
        [z, mixed, conditional[0], conditional[1], conditional[1] - conditional[0]], -1
    )


def features(values, steps, offsets, z, conditional, loc):
    # Use only the current and earlier snapshots. The slot chooser ignores all replies.
    records = []
    for i, ts in enumerate(steps):
        starts = (
            offsets[i]
            + np.r_[
                0, (2 ** np.searchsorted(ts, np.arange(ts[3]), side="right")).cumsum()
            ]
        )
        original = []
        for j, t in enumerate(ts[:4]):
            k = 2 ** (j + 1)
            snap = snapshot(values[:, starts[t] : starts[t] + k], j)[np.arange(16) % k]
            pos = np.full((16, 1), (j + 1) / 4)
            lag = np.full((16, 1), (ts[3] - t) / 64)
            original.append(
                np.concatenate([run.MASKS[:16, j, None], snap, pos, lag], axis=1)
            )
        past = np.stack(original, axis=1)
        prob = z[:, i].T
        a, b = conditional[:, :, loc[i]].transpose(1, 2, 0)
        var = prob * (1 - prob)
        current = np.stack(
            [
                prob,
                var,
                (1 - prob) * a + prob * b,
                a,
                b,
                b - a,
                var * (a - b) ** 2,
                prob - past[:, :, 1],
            ],
            axis=-1,
        )
        np.testing.assert_allclose(
            past[:, 3, 1:6], current[:, 3, [0, 2, 3, 4, 5]], rtol=0, atol=2e-12
        )
        records.append(np.stack([past, current], axis=-2))
    x = np.stack(records)
    assert x.shape == (len(steps), 16, 4, 2, 8) and np.isfinite(x).all()
    return x


def targets(p, steps, offsets, original, y):
    cost = []
    mass = []
    q = run.priors()[-1]
    for j, seq in enumerate(steps):
        # First four received bits, then sum out the 16 possible futures.
        ids = run.IDS ^ original[j]
        paths = run.indices(seq, offsets[j], original[j])[ids, seq[3] :]
        flags = run.MASKS[ids, :4].T
        a = p[np.arange(4)[:, None, None], flags[:, :, None], paths[None]]
        loss = ((a - y[j, seq[3] :]) ** 2).sum(-1)
        total = (loss * q[ids]).reshape(4, 16, 16).sum(1)
        prob = q[ids].reshape(16, 16).sum(0)
        cost.append(total.T / prob[:, None])
        mass.append(prob)
    return np.stack(cost), np.stack(mass)


def training():
    assert tree.sha(receipts.PATH) == TRAIN
    old = receipts.prior
    saved = old.b.fresh.read(receipts.PATH)
    assert saved["run"] == 1910 and saved["source"] == old.data.timing.TRAIN
    data, _ = old.data.timing.read()
    y = np.array([r["y"] for r in data["sets"][:4]], float).reshape(128, 64)
    rows = []
    steps = []
    originals = []
    for row, h in zip(saved["rows"], old.histories(), strict=True):
        v, j, fixture, _, args, _ = h
        assert (v, j, fixture) == (row["version"], row["index"], row["fixture"])
        assert [c["step"] for c in row["checks"]] == args[3]
        slots = receipts.select(args)
        assert slots == [c["branch"] for c in row["checks"]]
        value = tree.tree(args, slots)
        bits = int(np.array([c["bit"] for c in row["checks"]]) @ (2 ** np.arange(8)))
        tree.audit(args, slots, value, [bits, bits ^ 255])
        originals.append(bits)
        rows.append(value)
        steps.append(args[3])
        if j == 31:
            print(v, len(rows), flush=True)
    steps = np.stack(steps)
    assert steps.shape == (128, 8)
    offsets = np.cumsum([0] + [r.shape[1] for r in rows])
    values = np.concatenate(rows, axis=1)
    main = run.integrate(values, steps, run.priors()[-1:])[0]
    p, z, loc = study.condition(values, steps, main)
    x = features(values, steps, offsets, z, p, loc)
    costs, weights = targets(p, steps, offsets, originals, y)
    np.testing.assert_allclose(weights.sum(1), 1.0, rtol=0, atol=1e-13)
    return x, costs, weights


def held():
    doc, base = review.load(HELD)
    with np.load(tree.PATH, allow_pickle=False) as f:
        values = f["tree"]
    x = features(
        values,
        base["steps"],
        base["offsets"],
        doc["posterior"],
        doc["predictions"],
        doc["location"],
    )
    np.testing.assert_allclose(
        x[..., 1, 6], doc["impact"].transpose(1, 2, 0), rtol=0, atol=1e-14
    )
    return x


def prepare():
    x, c, w = training()
    return {
        "source": np.array(TRAIN),
        "held": np.array(HELD),
        "x": x,
        "cost": c,
        "prob": w,
        "test": held(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    print(tree.sha(PATH), doc["x"].shape, doc["test"].shape)
