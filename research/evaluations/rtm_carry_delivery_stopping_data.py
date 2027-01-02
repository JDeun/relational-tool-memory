"""R1933. Prefix-only stopping features and exact training-only suffix rewards."""

import numpy as np
import rtm_carry_delivery_policy as policy
import rtm_carry_delivery_review_data as data
import rtm_carry_delivery_stopping_bound as bound
import torch

study = bound.study
run = study.run
tree = study.tree
sha = tree.sha
PATH = study.PATH.with_name("rtm-autoresearch-1933-stopping-data.npz")
INDEX = np.stack([2 ** (j + 1) - 2 + run.IDS % 2 ** (j + 1) for j in range(7)])


def training():
    receipts = data.receipts
    assert sha(receipts.PATH) == data.TRAIN
    saved = receipts.prior.b.fresh.read(receipts.PATH)
    archive, _ = receipts.prior.data.timing.read()
    assert saved["run"] == 1910 and saved["source"] == receipts.prior.data.timing.TRAIN
    y = np.asarray([r["y"] for r in archive["sets"][:4]], float).reshape(128, 64)
    pieces, steps, bits = [], [], []
    for row, h in zip(saved["rows"], receipts.prior.histories(), strict=True):
        v, j, fixture, _, args, _ = h
        assert (v, j, fixture) == (row["version"], row["index"], row["fixture"])
        checks = row["checks"]
        slots = receipts.select(args)
        assert args[3] == [c["step"] for c in checks] and slots == [
            c["branch"] for c in checks
        ]
        values = tree.tree(args, slots)
        word = int(np.asarray([c["bit"] for c in checks]) @ (2 ** np.arange(8)))
        tree.audit(args, slots, values, [word, word ^ 255])
        pieces.append(values)
        steps.append(args[3])
        bits.append(word)
        if j == 31:
            print(v, len(steps), flush=True)
    steps = np.stack(steps)
    values = np.concatenate(pieces, axis=1)
    base = {
        "steps": steps,
        "offsets": np.cumsum([0] + [v.shape[1] for v in pieces]),
        "original": np.array(bits),
        "predictions": run.integrate(values, steps, run.priors()[-1:]),
    }
    return values, base, y


def inputs(values, steps, offset, p, impact, expected):
    # Positions for hypothetical received words only. No oracle labels or original flags.
    pos = run.indices(steps, offset, 0)[:, steps]
    rank, slot = study.choose(impact[:, pos].transpose(2, 1, 0))
    targets = slot[4:]
    records = []
    past = []
    for j, t in enumerate(steps[:7]):
        k = 2 ** (j + 1)
        ids = np.arange(k)
        idx = pos[:k, j]
        values_now = values[:, idx]
        snap = data.snapshot(values_now, j)
        first = np.column_stack([run.MASKS[:k, j], snap, np.full(k, (j + 1) / 8)])
        past.append(first)
        pick = targets[j, :k]
        earlier = np.stack([x[ids % len(x)] for x in past])[pick, ids]
        earlier = np.column_stack([earlier, (t - steps[pick]) / 64])
        prior = run.priors()[-1][None, :] * run.MASKS[:, : j + 1].T
        mass = np.exp(values_now[0] - values_now[0].max())
        z = (run.kernel(prior, k) @ mass)[pick, ids] / (
            run.kernel(run.priors()[-1:], k)[0] @ mass
        )
        a, b = p[pick, :, idx].T
        benefit = impact[pick, idx]
        np.testing.assert_allclose(
            benefit, z * (1 - z) * (a - b) ** 2, rtol=0, atol=1e-12
        )
        current = np.column_stack(
            [
                z,
                (1 - z) * a + z * b,
                a,
                b,
                b - a,
                benefit,
                np.full(k, (j + 1) / 8),
                np.full(k, t / 64),
            ]
        )
        if j == 3:
            ref = expected[ids, pick].copy()
            ref[:, 0, 6] *= 0.5
            np.testing.assert_allclose(earlier, ref[:, 0], rtol=0, atol=2e-12)
            np.testing.assert_allclose(
                current[:, :6], ref[:, 1, [0, 2, 3, 4, 5, 6]], rtol=0, atol=2e-12
            )
        records.append(np.stack([earlier, current], axis=1))
    x = np.concatenate(records)
    assert x.shape == (254, 2, 8) and np.isfinite(x).all()
    hits = x[INDEX, 1, 5] >= 0.01
    off = np.vstack([hits, np.ones(256, bool)]).argmax(0)
    np.testing.assert_array_equal(off, rank[0])
    return x, targets


def prepare():
    assert sha(study.PATH) == bound.LOCK and sha(data.PATH) == policy.LOCK
    with np.load(data.PATH, allow_pickle=False) as raw:
        train_ref, test_ref = raw["x"], raw["test"]
    values, base, y = training()
    p, impact = study.conditional(values, base["steps"], base["predictions"][-1])
    x, rewards, weights = [], [], []
    for i, ts in enumerate(base["steps"]):
        a, targets = inputs(values, ts, base["offsets"][i], p, impact, train_ref[i])
        gains, flips = bound.suffix(base, p, i, y[i])
        x.append(a)
        weights.append(run.priors()[-1, flips])
        rewards.append(
            np.stack([g[k, run.IDS] for k, g in zip(targets, gains, strict=True)])
        )
    np.testing.assert_allclose(np.sum(weights, axis=1), 1, rtol=0, atol=1e-13)
    held = study.trial.load(study.study.LOCK)
    with np.load(tree.PATH, allow_pickle=False) as f:
        values = f["tree"]
    with np.load(study.PATH, allow_pickle=False) as f:
        decisions = f["decisions"]
    p, impact = study.conditional(values, held["steps"], held["predictions"][-1])
    test = []
    for i, ts in enumerate(held["steps"]):
        a, targets = inputs(values, ts, held["offsets"][i], p, impact, test_ref[i])
        np.testing.assert_array_equal(targets, decisions[i, 1, 4:])
        test.append(a)
    return {
        "source": np.array(bound.LOCK),
        "train": np.array(data.TRAIN),
        "x": np.stack(x),
        "gain": np.stack(rewards),
        "prob": np.stack(weights),
        "test": np.stack(test),
    }


def save(path, doc):
    if not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(path, allow_pickle=False) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    print(sha(path), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    save(PATH, doc)
    print(doc["x"].shape, doc["test"].shape)
