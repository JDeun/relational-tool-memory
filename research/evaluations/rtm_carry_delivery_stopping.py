"""R1930. Spend one lookup at a stopping time chosen from received observations only."""

import hashlib

import numpy as np
import rtm_carry_delivery_review_bound as old
import torch

review = old.trial
study = review.study
trial = review.trial
run = study.run
tree = study.tree
PATH = tree.PATH.with_name("rtm-autoresearch-1930-stopping.npz")
NAMES = (
    ("adaptive", "early", "late", "newest")
    + tuple(f"fixed{i}" for i in range(1, 9))
    + ("mixture", "interval")
)


def conditional(values, steps, main):
    # Integrate over unknown errors in every unverified reply.
    counts = 2 ** (steps[:, :, None] <= np.arange(64)).sum(1).ravel()
    starts = counts.cumsum() - counts
    p = np.broadcast_to(main, (8, 2, len(main))).copy()
    impact = np.full((8, len(main)), -1.0)
    prior = run.priors()[-1][None, None, :] * (
        run.MASKS.T[:, None, :] == np.arange(2)[None, :, None]
    )
    for j in range(1, 9):
        k = 2**j
        idx = starts[counts == k][None, :] + np.arange(k)[:, None]
        log, prob = values[:, idx]
        mass = np.exp(log - log.max(0))
        h = run.kernel(prior[:j].reshape(-1, 256), k).reshape(-1, k)
        den = (h @ mass).reshape(j, 2, *idx.shape)
        num = (h @ (mass * prob)).reshape(den.shape)
        assert den.min() > 0
        tmp = num / den
        z = den[:, 1] / den.sum(1)
        a, b = tmp[:, 0], tmp[:, 1]
        np.testing.assert_allclose(
            (1 - z) * a + z * b, np.broadcast_to(main[idx], z.shape), rtol=0, atol=2e-12
        )
        p[:j, :, idx] = tmp.clip(0, 1)
        impact[:j, idx] = z * (1 - z) * (a - b) ** 2
    return p, impact


def choose(impact):
    # Rows index the check number, columns are received sequences, never original bits.
    assert impact.shape == (8, 256, 8)
    seq = np.arange(8)
    best = impact.max(-1)
    loc = (impact >= best[..., None] - 1e-12).argmax(-1)
    latest = impact[seq, :, seq]
    assert np.all(loc <= seq[:, None])
    ranks = []
    slots = []
    for a, threshold, now in (
        (best, 0.01, False),
        (best, 0.0025, False),
        (best, 0.04, False),
        (latest, 0.01, True),
    ):
        reached = a >= threshold
        reached[-1] = True
        t = reached.argmax(0)
        ranks.append(t)
        slots.append(t if now else loc[t, run.IDS])
    rank = np.vstack([*ranks, np.broadcast_to(seq[:, None], loc.shape)])
    slot = np.vstack([*slots, loc])
    for j in range(1, 9):
        # By check j the decision to stop and the selected location are prefix-measurable.
        code = np.where(rank < j, rank * 8 + slot, -1)
        assert not np.ptp(code.reshape(len(rank), -1, 2**j), axis=1).any()
    return rank, slot


def forecast(base, p, j, rank, slot):
    steps = base["steps"][j]
    original = base["original"][j]
    idx = run.indices(steps, base["offsets"][j], original)
    received = original ^ run.IDS
    t = steps[rank[:, received]]
    where = slot[:, received]
    flag = run.MASKS[run.IDS[None, :], where]
    out = p[where[..., None], flag[..., None], idx[None]]
    prior = base["predictions"][[7, 5]][:, idx]
    used = np.where(np.arange(64) >= t[..., None], out, prior[0])
    return np.concatenate([used, prior])


def prepare():
    doc, base = review.load(old.LOCK)
    with np.load(tree.PATH, allow_pickle=False) as f:
        values = f["tree"]
    p, impact = conditional(values, base["steps"], base["predictions"][-1])
    np.testing.assert_allclose(
        impact[:4, doc["location"]], doc["impact"], rtol=0, atol=2e-12
    )
    digest = hashlib.sha256()
    result = []
    for j, ts in enumerate(base["steps"]):
        positions = run.indices(ts, base["offsets"][j], 0)[:, ts]
        rank, slot = choose(impact[:, positions].transpose(2, 1, 0))
        np.testing.assert_array_equal(slot[7], doc["choice"][0, j, run.IDS % 16])
        pred = forecast(base, p, j, rank, slot)
        ref = review.actions(doc, base, j)[0][0]
        np.testing.assert_allclose(pred[7], ref, rtol=0, atol=2e-12)
        digest.update(pred.astype("<f8", copy=False).tobytes())
        result.append(np.stack([rank, slot]).astype(np.uint8))
    record = {
        "source": np.array(old.LOCK),
        "names": np.array(NAMES),
        "decisions": np.stack(result),
        "forecasts": np.array(digest.hexdigest()),
        "conditional": np.array(
            hashlib.sha256(p.astype("<f8", copy=False).tobytes()).hexdigest()
        ),
    }
    return record, base, p


def verify():
    record, base, p = prepare()
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in record.items():
            np.testing.assert_array_equal(f[k], v)
    return record, base, p


if __name__ == "__main__":
    torch.set_num_threads(1)
    if not PATH.exists():
        doc, _, _ = prepare()
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    record, _, _ = verify()
    print(tree.sha(PATH), record["forecasts"], record["conditional"])
