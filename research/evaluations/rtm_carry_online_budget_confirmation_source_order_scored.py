"""R5718. Verify partially coupled native outputs and score preregistered decisions."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_paired as frozen
from rtm_carry_online_budget_confirmation_source_order_partial_stats import bootstrap

source, check = frozen.source, frozen.check
provider = frozen.provider
REG = frozen.REG
SEAL = "58074d9e8d8faaac2f4c9bf22de3adbe294f8b2e"
LOCK = "7b13585fd72039f9939bf14ed4688ab42209fbab1012e6246b7df1bb6af1d8cf"
DEST = check.ROOT / "rtm-autoresearch-5718-confirmation-source-order_scored.json"
RAW = DEST.with_suffix(".npz")
ARMS = frozen.ARMS
K, N = frozen.K, frozen.N
PRICE = frozen.bound.shifted.PRICE
LAMBDAS = provider.LAMBDAS
BLOCKS = provider.BLOCKS_PER_RATE
FIELDS = ("loss", "brier", "query", "lambdaMAE", "top")
KEYS = (
    "run",
    "registration",
    "seal",
    "source",
    "arms",
    "names",
    "seeds",
    "fields",
    "price",
    "lambdas",
    "draws",
    "seed",
    "threshold",
)
EPS = 0.001


def acquire():
    server = provider.Provider(outcomes=True)
    return np.array(
        [[server.targets(i * 2 * K + j) for j in range(K, 2 * K)] for i in range(N)]
    )


def validate(v, y):
    w = provider.worlds()
    x, b, z, s, t, mode, fs, ft = np.moveaxis(w, -1, 0)
    if np.any((x == z) | (b == z) | (x == b)):
        raise ValueError("Aliased intervention")
    c = v["classes"]
    hist = np.stack(
        (
            x,
            *[np.where(j == i, x, b) for j in (s, t) for i in range(2)],
            np.where(mode == 0, x, z),
        ),
        -1,
    )
    np.testing.assert_array_equal(c, hist)
    expected = np.where(
        (mode[..., None] == 2) & ((t ^ ft)[..., None] == np.arange(2)),
        z[..., None],
        hist[..., 3:5],
    )
    np.testing.assert_array_equal(
        frozen.decode(v["past"], frozen.CH[2]), expected[:, :K]
    )
    np.testing.assert_array_equal(y, expected[:, K:])
    np.testing.assert_array_equal(
        v["records"], np.where(mode[:, :K] == 2, (2 * fs + ft)[:, :K], -1)
    )
    np.testing.assert_array_equal(v["peer"], np.where(mode != 0, s, -1))
    yes = frozen.responses(c, frozen.prepare(c), v["replies"])
    np.testing.assert_array_equal(yes, (mode == 2) & (fs == 0))
    if np.any((mode == 0)[:, :, None, None, None][:, K:] & v["ask"]):
        raise ValueError("Inactive probe")
    return w, yes[:, K:]


def score(p, ask, c, y):
    _n, _k = c.shape[:2]
    old = c[:, :, 3:5].reshape(-1, 2)
    now = c[:, :, 5].ravel()
    truth = y.reshape(-1, 2)
    raw, acc = frozen.bound.shifted.four.sparse_score(
        p.reshape(-1, *p.shape[2:]), old, now, truth
    )
    raw = raw.reshape(ask.shape)
    return raw + ask * PRICE, raw, acc.reshape(ask.shape)


def informed(c, yes, y, rate):
    # Enumerate sentinel direction, target direction and scope. A historical
    # inspection observes a change only when shared with sentinel flip zero.
    s, t, shared = np.array(list(np.ndindex(2, 2, 2))).T
    law = (1 + rate[:, None] * np.where(s == t, 1.0, -1.0)) / 8
    moved = (t[:, None] == np.arange(2)) & (shared[:, None] == 1)
    hit = (s == 0) & (shared == 1)

    def conditional(mask):
        w = law[:, mask]
        return ((w @ moved[mask]) / w.sum(-1, keepdims=True))[:, None]

    prior, neg, pos = conditional(np.ones(8, bool)), conditional(~hit), conditional(hit)

    def risk(p):
        return (p * (1 - p)).sum(-1)

    gain = risk(prior) - 0.75 * risk(neg) - 0.25 * risk(pos)
    active, _, _, hist = frozen.prepare(c)
    ask = active & (gain > PRICE)
    prob = np.where(yes[..., None], pos, neg)
    prob = np.where(ask[..., None], prob, active[..., None] * prior)
    p = np.where(hist[..., None] == 0, prob, prob[..., ::-1])
    loss, _, _ = score(p[:, :, None, None, None], ask[:, :, None, None, None], c, y)
    return loss[:, :, 0, 0, 0], ask, p


def metrics(v, c, y, rate):
    loss, raw, top = score(v["post"], v["ask"], c, y)
    err = abs(v["means"] - rate[:, None, None, None])
    values = np.stack(
        [loss.mean(1), raw.mean(1), v["ask"].mean(1), err, top.mean(1)], -1
    )
    return loss, values.reshape(len(LAMBDAS), BLOCKS, *values.shape[1:])


def gates(diff, interval):
    passed = (diff >= EPS) & (interval[..., 0] > 0)
    return np.stack((passed[..., [0, 5]].all(-1), passed[..., [1, 2, 3]].all(-1)), -1)


def report(collect=False):
    source.prev.verify(frozen.DEST, LOCK)
    if collect and (RAW.exists() or DEST.exists()):
        raise FileExistsError("Replay saved targets")
    if frozen.seal() != LOCK:
        raise ValueError("Changed forecasts")
    with np.load(frozen.RAW) as f:
        v = {
            k: f[k]
            for k in (
                "classes",
                "past",
                "records",
                "peer",
                "replies",
                "ask",
                "means",
                "wrong",
                "fixed",
                "post",
            )
        }
    if collect:
        text = acquire()
    else:
        with np.load(RAW) as f:
            text = f["strings"]
    y = frozen.decode(text, frozen.CH[2])
    w, yes = validate(v, y)
    c = v["classes"][:, K:]
    rate = np.repeat(LAMBDAS, BLOCKS)
    ref, queries, pred = informed(c, yes, y, rate)
    loss, blocks = metrics(v, c, y, rate)
    d, ci = bootstrap(blocks[..., 0])
    point = gates(d, ci)
    groups = blocks.mean(1)
    means = groups.mean(0)
    changed = (abs(v["wrong"] - v["means"]) > 1e-10).sum(0)
    restore = abs(v["fixed"] - v["means"]).max(0)
    np.testing.assert_allclose(
        means[..., 1:, 0] - means[..., :1, 0], d, atol=1e-12, rtol=0
    )
    if restore.max() > 1e-10:
        raise ValueError("Restoration")
    doc = {
        "run": 5718,
        "registration": REG,
        "source": LOCK,
        "seal": SEAL,
        "arms": ARMS,
        "names": frozen.transfer.frozen.NAMES,
        "seeds": frozen.frozen.shared.live.SEEDS,
        "fields": FIELDS,
        "price": PRICE,
        "lambdas": LAMBDAS,
        "draws": 5000,
        "seed": 571800,
        "threshold": EPS,
        "blocks": N,
        "perBlock": K,
        "nativeTargets": y.size,
        "oracleLoss": ref.reshape(len(LAMBDAS), -1).mean(-1).tolist(),
        "passRelation": bool(point[..., 0].all()),
        "passUnique": bool(point[..., 1].all()),
        "overall": means.tolist(),
        "difference": d.tolist(),
        "interval": ci.tolist(),
        "restorationMax": float(restore.max()),
        "axes": {
            "worlds": "block episode x/y/z/sentinel/target/mode/sentinelFlip/targetFlip; scoring only",
            "strings/labels": "block held-out episode target",
            "loss": "block held-out episode backbone seed arm",
            "byBlock": "lambda block backbone seed arm field",
            "byRate": "lambda backbone seed arm field",
            "overall": "backbone seed arm field",
            "difference/interval": "backbone seed control-minus-hidden [lower/upper]",
            "oracleLosses/oracleQueries/oraclePredictions": "block held-out episode [target]",
            "changes/restore": "backbone seed arm affected blocks/max error",
            "point": "backbone seed relation/unique",
        },
    }
    return doc, {
        "worlds": w.astype(np.int8),
        "strings": text,
        "labels": y,
        "loss": loss,
        "byBlock": blocks,
        "byRate": groups,
        "overall": means,
        "difference": d,
        "interval": ci,
        "point": point,
        "oracleLosses": ref,
        "oracleQueries": queries,
        "oraclePredictions": pred,
        "changes": changed,
        "restore": restore,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    source.store_results(*report(parser.parse_args().collect), DEST, KEYS)
