"""R5719. Allocate the same number of interventions in each batch, then replay."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_scored as scored

frozen = scored.frozen
check, source = scored.check, scored.source
REG = "afa79677f7b864a7a873e008635be18fb7e9a5a8"
LOCK = "d043fd217f8a986d10e0345635b1dc5c90107bc674d1a40cf939889d9fe92337"
DEST = check.ROOT / "rtm-autoresearch-5719-confirmation-source-order_quota.json"
RAW = DEST.with_suffix(".npz")
ARMS = (*scored.ARMS, "randomHidden", "rankedFixed", "informed")
FIELDS = ("loss", "brier", "top", "query")
KEYS = (
    "run",
    "registration",
    "source",
    "arms",
    "names",
    "seeds",
    "fields",
    "price",
    "draws",
    "bootstrapSeed",
    "tieSeed",
    "fraction",
)
G = scored.BLOCKS
K = scored.K
TIE = 571900
BOOT = 571901
DRAWS = 5000


def batch(x):
    if x.shape[:2] != (scored.N, K):
        raise ValueError("Expected all trial blocks")
    return (
        x.reshape(4, G, K, *x.shape[2:]).swapaxes(0, 1).reshape(G, 4 * K, *x.shape[2:])
    )


def allocate(active, priority, tie):
    # Neither the position in a batch nor the condition enters ranking.
    if (
        active.shape != tie.shape
        or priority.shape[:2] != active.shape
        or active.dtype != bool
        or not np.isfinite(priority).all()
    ):
        raise ValueError("Bad allocation inputs")
    n = active.shape[1]
    np.testing.assert_array_equal(
        np.sort(tie, axis=1), np.broadcast_to(np.arange(n), tie.shape)
    )
    tail = (1,) * (priority.ndim - 2)
    eligible = active.reshape(*active.shape, *tail)
    random = np.broadcast_to(tie.reshape(*tie.shape, *tail), priority.shape)
    ordered = np.lexsort((random, np.where(eligible, -priority, np.inf)), axis=1)
    rank = np.empty_like(ordered)
    np.put_along_axis(
        rank,
        ordered,
        np.broadcast_to(np.arange(n).reshape(1, n, *tail), priority.shape),
        axis=1,
    )
    quota = active.sum(1) * 7 // 10
    ask = rank < quota.reshape(-1, 1, *tail)
    if (ask & ~eligible).any():
        raise ArithmeticError("Inactive query")
    np.testing.assert_array_equal(
        ask.sum(1), np.broadcast_to(quota.reshape(-1, *tail), ask.sum(1).shape)
    )
    return ask, quota


def policies(means, rate):
    h, f = means[..., :1], means[..., 6:7]
    ref = np.broadcast_to(rate[:, None, None, None], h.shape)
    priority = np.concatenate((means, f, h, ref), -1)
    prediction = np.concatenate((means, h, f, ref), -1)
    return priority, prediction


def forecast(active, hist, yes, ask, p):
    # Because historical-query and alternate-query branches are symmetric,
    # all arms reuse the historical query only on their selected rows.
    response = ask & yes[:, :, None, None, None]
    u = np.where(response, (1 + p) / 2, (1 - p) / 6)
    v = np.where(response, (1 - p) / 2, (1 + p) / 6)
    r = hist[:, :, None, None, None]
    selected = np.stack((np.where(r == 0, u, v), np.where(r == 0, v, u)), axis=-1)
    return np.where(
        ask[..., None], selected, active[:, :, None, None, None, None] * 0.25
    )


def bootstrap(bygroup, draws=DRAWS):
    # Orient both contrasts positively for hidden improvements.
    d = bygroup[..., 1:, :] - bygroup[..., :1, :]
    d = d[..., [0, 2]] * np.array([1.0, -1.0])
    rng = np.random.Generator(np.random.PCG64(BOOT))
    n = len(d)
    idx = rng.integers(n, size=(draws, n))
    counts = np.bincount(
        (idx + np.arange(draws)[:, None] * n).ravel(), minlength=draws * n
    ).reshape(draws, n)
    values = (counts @ d.reshape(n, -1) / n).reshape(draws, *d.shape[1:])
    return d.mean(0), np.moveaxis(np.quantile(values, [0.025, 0.975], axis=0), 0, -1)


def gates(d, ci):
    cost = (d[..., 0] >= 0.001) & (ci[..., 0, 0] > 0)
    acc = (d[..., 1] > 0) & (ci[..., 1, 0] > 0)
    return np.stack((cost[..., 6], acc[..., 6], cost[..., [2, 3]].all(-1)), -1)


def report():
    source.prev.verify(scored.DEST, LOCK)
    source.prev.verify(frozen.DEST, scored.LOCK)
    with np.load(frozen.RAW) as f:
        c = batch(f["classes"][:, K:])
        means = f["means"]
        reply = batch(f["replies"][:, K:])
    active, peer, pair, hist = frozen.prepare(c)
    priority, values = policies(means, np.repeat(scored.LAMBDAS, G))

    def expand(x):
        return batch(np.broadcast_to(x[:, None], (len(x), K, *x.shape[1:])))

    rng = np.random.Generator(np.random.PCG64(TIE))
    tie = np.stack([rng.permutation(active.shape[1]) for _ in active])
    ask, quota = allocate(active, expand(priority), tie)
    np.testing.assert_array_equal(ask[..., 6], ask[..., 7])
    np.testing.assert_array_equal(ask[..., 0], ask[..., 8])
    yes = frozen.responses(c, (active, peer, pair, hist), reply)
    post = forecast(active, hist, yes, ask, expand(values))
    with np.load(scored.RAW) as f:
        truth = batch(f["labels"])
    loss, brier, acc = scored.score(post, ask, c, truth)
    bygroup = np.stack([x.mean(1) for x in (loss, brier, acc, ask)], axis=-1)
    byrate = np.stack(
        [
            x.reshape(G, 4, K, *x.shape[2:]).mean((0, 2))
            for x in (loss, brier, acc, ask)
        ],
        axis=-1,
    )
    diff, ci = bootstrap(bygroup)
    passed = gates(diff, ci)
    overall = bygroup.mean(0)
    np.testing.assert_allclose(byrate.mean(0), overall, rtol=0, atol=1e-12)
    doc = {
        "run": 5719,
        "registration": REG,
        "source": LOCK,
        "arms": ARMS,
        "names": frozen.transfer.frozen.NAMES,
        "seeds": frozen.frozen.shared.live.SEEDS,
        "fields": FIELDS,
        "price": scored.PRICE,
        "draws": DRAWS,
        "bootstrapSeed": BOOT,
        "tieSeed": TIE,
        "fraction": 0.7,
        "groups": G,
        "active": int(active.sum()),
        "inspections": int(quota.sum()),
        "overall": overall.tolist(),
        "passAllocation": bool(passed[..., 0].all()),
        "passAccuracy": bool(passed[..., 1].all()),
        "passUnique": bool(passed[..., 2].all()),
        "axes": {
            "tie": "group case shared tie rank",
            "quota": "group",
            "ask": "group case backbone seed arm",
            "post": "as ask plus target, probability on new anchor order, remaining on own old order",
            "byGroup/byRate": "group or condition, backbone seed arm field",
            "overall": "backbone seed arm field",
            "difference/interval": "backbone seed comparator, comparator loss minus hidden or hidden accuracy minus comparator [low/high]",
            "passed": "backbone seed allocation/accuracy/unique",
        },
    }
    return doc, {
        "tie": tie,
        "quota": quota,
        "ask": ask,
        "post": post,
        "byGroup": bygroup,
        "byRate": byrate,
        "overall": overall,
        "difference": diff,
        "interval": ci,
        "passed": passed,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(*report(), DEST, KEYS)
