"""R1291. Learn a conditional library of temporary rules from paired training probes."""

from time import perf_counter

import numpy as np
import rtm_age_reassess as replay
import torch

source, b, score = replay.source, replay.b, replay.score
digest = score.digest
PATH = score.root / "rtm-autoresearch-1291-library.json.gz"


def atoms(first, likelihood, active):
    assert likelihood.shape == (len(active), len(first)) and active.dtype == bool
    assert (likelihood > 0).all() and active.any() and (~active).any()

    def product(x):
        z = np.log(x).sum(0)
        return np.exp(z - z.max())

    a = first * product(likelihood[~active])
    return a / a.sum(), product(likelihood[active])


def collect():
    run = source.plan.run
    archive, key = run.published()
    _, phase, check = source.prior.teacher.pairing()
    assert key == check
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    select = source.plan.select
    rows = []
    for i, v in enumerate(run.versions[:4]):
        twins = []
        for j, version in enumerate((v, v + 4)):
            item = archive["entries"][str(version)]
            current = []
            with run.twins.active(version):
                for g, (initial, steps, _) in enumerate(
                    select.initial_states(weights, item, i + 4 * j, [True] * 16, 1)
                ):
                    if not item["matched"][g]:
                        continue
                    st = select.state(initial)
                    np.testing.assert_allclose(
                        st.entry.sum(0)[0].numpy(),
                        weights.prior.numpy(),
                        atol=1e-12,
                        rtol=0,
                    )
                    first = (st.fixed + st.waiting).numpy()
                    likelihood = np.stack([row[0].numpy().sum(1) for row in steps])
                    active = np.isin(phase[0, j, i, len(current)], [1, 2])
                    a, l = atoms(first, likelihood, active)
                    current.append((a, l))
            assert len(current) == 8
            twins.append(np.array(current))
        np.testing.assert_allclose(twins[0], twins[1], atol=1e-12, rtol=0)
        rows.extend(twins[0])
    a, l = map(np.stack, zip(*rows, strict=True))
    assert a.shape == l.shape == (32, 99)
    return a, l, weights.prior.numpy(), key


def em(a, l, prior, strength):
    assert len(a) == len(l) and strength > 0 and prior.min() > 0
    np.testing.assert_allclose(a.sum(1), 1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(prior.sum(), 1, rtol=0, atol=1e-10)
    t = np.tile(prior, (a.shape[1], 1))
    trace = []
    for i in range(65):
        prob = (a @ t * l).sum(1)
        assert prob.min() > 0
        trace.append(float(np.log(prob).sum() + strength * (np.log(t) * prior).sum()))
        if i == 64:
            break
        counts = t * (a.T @ (l / prob[:, None]))
        assert abs(counts.sum() - len(l)) < 1e-9
        z = counts + strength * prior
        t = z / z.sum(1, keepdims=True)
    assert min(np.diff(trace)) >= -1e-9 and np.isfinite(t).all()
    return t, trace


def learn(a, l, prior):
    u, base = em(np.ones((len(a), 1)), l, prior, 1.0)
    n = len(a)
    shuffled = np.roll(l.reshape(-1, 8, len(prior)), 1, axis=1).reshape(l.shape)
    matrices = {
        "frozen": np.tile(prior, (len(prior), 1)),
        "pooled": np.tile(u[0], (len(prior), 1)),
    }
    history = {"pooled": base}
    for name, values, k in (
        ("linked", l, 1),
        ("strong", l, 8),
        ("shuffled", shuffled, 1),
    ):
        matrices[name], history[name] = em(a, values, u[0], k)
    assert n in (24, 32)
    return matrices, history


def prepare():
    a, l, p, key = collect()
    folds = []
    begin = perf_counter()
    for i in range(4):
        test = np.arange(32) // 8 == i
        fits, _ = learn(a[~test], l[~test], p)

        def likelihood(t, mask):
            return np.log(((a[mask] @ t) * l[mask]).sum(1)).tolist()

        folds.append(
            {
                k: {"train": likelihood(t, ~test), "test": likelihood(t, test)}
                for k, t in fits.items()
            }
        )
    matrices, hist = learn(a, l, p)
    print("fit seconds", perf_counter() - begin)
    return {
        "run": 1291,
        "source": key,
        "a": a.tolist(),
        "likelihood": l.tolist(),
        "prior": p.tolist(),
        "folds": folds,
        "em": hist,
        "tables": {k: v.tolist() for k, v in matrices.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    record = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, record)
    assert b.fresh.read(PATH) == record
    print(digest(record))
    for k in record["tables"]:
        print(
            k,
            [
                [
                    round(np.mean(fold[k][s]) - np.mean(fold["pooled"][s]), 6)
                    for fold in record["folds"]
                ]
                for s in ("train", "test")
            ],
        )
