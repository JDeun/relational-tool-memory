"""R5724. Score switched timing histories after replaying the forecast seal."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_timeforecast as frozen

source, check, data = frozen.source, frozen.check, frozen.data
scored = data.previous.scored
REG = frozen.REG
SEAL = "73cdd28b1304dfaae46f08f0cdd6905be209e155"
LOCK = "1a819c2ba6cb86283f406cd0c7c79ea90e21e3121bce26d253b06491311def53"
DEST = check.ROOT / "rtm-autoresearch-5724-confirmation-source-order_timescore.json"
RAW = DEST.with_suffix(".npz")
ARMS = frozen.ARMS
FIELDS = ("loss", "brier", "check", "top")
KEYS = (
    "run",
    "registration",
    "seal",
    "source",
    "models",
    "arms",
    "names",
    "seeds",
    "rates",
    "draws",
    "bootstrapSeed",
    "price",
    "fields",
    "margin",
)
DRAWS = 5000
BOOT = 572400
MARGIN = 0.001
N = frozen.N
RATES = frozen.RATES


def bootstrap(group, draws=DRAWS):
    # Resample whole independent histories within each fixed transition rate.
    if (
        group.ndim != 5
        or len(group) != 3
        or group.shape[-3:] != (2, 3, len(ARMS))
        or not np.isfinite(group).all()
    ):
        raise ValueError("Expected three strata of block losses")
    delta = group[..., 1:] - group[..., :1]
    point = delta.mean((0, 1))
    k, n = group.shape[:2]
    matrix = delta.reshape(k * n, -1)
    rng = np.random.Generator(np.random.PCG64(BOOT))
    result = np.empty((draws, matrix.shape[1]))
    for start in range(0, draws, 64):
        dest = result[start : start + 64]
        size = len(dest)
        idx = rng.integers(n, size=(size, k, n))
        idx += n * np.arange(size * k).reshape(size, k, 1)
        counts = np.bincount(idx.ravel(), minlength=size * k * n).reshape(size, k * n)
        dest[:] = (counts @ matrix) / (k * n)
    ci = np.quantile(result, [0.025, 0.975], axis=0).T.reshape(*point.shape, 2)
    return point, ci


def gates(diff, ci):
    good = (diff >= MARGIN) & (ci[..., 0] > 0)

    def passes(*names):
        return good[..., [ARMS.index(name) - 1 for name in names]].all(-1)

    return np.stack(
        (
            passes("jointOff", "main"),
            passes("count"),
            passes("preMLP", "coefficients", "direct", "pattern", "count", "whole"),
        ),
        -1,
    )


def validate(w, v, y):
    x, b, z, s, t, mode, fs, ft = np.moveaxis(w, -1, 0)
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
    valid = np.where(
        (mode[..., None] == 2) & ((t ^ ft)[..., None] == np.arange(2)),
        z[..., None],
        hist[..., 3:5],
    )
    np.testing.assert_array_equal(
        frozen.paired.decode(v["past"], frozen.CH[2]), valid[:, :3]
    )
    np.testing.assert_array_equal(y, valid[:, 3:])
    np.testing.assert_array_equal(v["records"], (2 * fs + ft)[:, :3])
    use = np.concatenate((np.ones((len(c), 3), bool), v["ask"].any((2, 3, 4))), 1)
    np.testing.assert_array_equal(v["replies"] != "", use)
    if (use & (mode == 0)).any():
        raise ValueError("Extra test")
    expected = np.where((mode == 2) & (fs == 0), z, x)
    pair = frozen.paired.prepare(c)[2]
    options = np.array(data.base.options(frozen.CH[1]))
    bit = np.take_along_axis(
        frozen.paired.transfer.CODES[expected], pair[..., None], -1
    )[..., 0]
    np.testing.assert_array_equal(v["replies"][use], options[pair, bit][use])
    np.testing.assert_array_equal(v["ask"][..., 0], v["ask"][..., 8])
    np.testing.assert_allclose(
        v["post"][..., 0, :], v["post"][..., 8, :], atol=1e-8, rtol=0
    )


def report(collect=False):
    source.prev.verify(frozen.DEST, LOCK)
    if collect and (DEST.exists() or RAW.exists()):
        raise FileExistsError("Replay archived outcomes")
    if frozen.seal() != LOCK:
        raise ValueError("Forecast seal mismatch")
    with np.load(frozen.RAW) as f:
        v = {k: f[k] for k in ("classes", "past", "records", "replies", "ask", "post")}
    rates = np.repeat(RATES, N)
    w, states = data.draw(
        np.random.Generator(np.random.PCG64(frozen.SEED)), rates, training=False
    )
    if collect:
        server = data.Server(w, frozen.CH, outcomes=True)
        text = np.array(
            [[server.targets(i * 11 + j) for j in range(3, 11)] for i in range(len(w))]
        )
    else:
        with np.load(RAW) as f:
            text = f["strings"]
    y = frozen.paired.decode(text, frozen.CH[2])
    validate(w, v, y)
    loss, brier, top = scored.score(v["post"], v["ask"], v["classes"][:, 3:], y)
    bygroup = np.stack([x.mean(1) for x in (loss, brier, v["ask"], top)], -1).reshape(
        3, N, 2, 3, len(ARMS), 4
    )
    means = bygroup.mean((0, 1))
    byrate = bygroup.mean(1)
    diff, ci = bootstrap(bygroup[..., 0])
    passed = gates(diff, ci)
    np.testing.assert_allclose(
        means[..., 1:, 0] - means[..., :1, 0], diff, atol=1e-10, rtol=0
    )
    doc = {
        "run": 5724,
        "registration": REG,
        "seal": SEAL,
        "source": LOCK,
        "models": frozen.MODELS,
        "arms": ARMS,
        "names": frozen.paired.transfer.frozen.NAMES,
        "seeds": frozen.live.SEEDS,
        "rates": RATES,
        "draws": DRAWS,
        "bootstrapSeed": BOOT,
        "price": scored.PRICE,
        "fields": FIELDS,
        "margin": MARGIN,
        "groups": len(w),
        "nativeTargets": y.size,
        "overall": means.tolist(),
        "passRelation": bool(passed[..., 0].all()),
        "passTime": bool(passed[..., 1].all()),
        "passUnique": bool(passed[..., 2].all()),
        "axes": {
            "strings/labels": "group future episode target",
            "worlds": "group event x y z s t mode flipS flipT",
            "states": "group time actual coupling states, audit only",
            "loss": "group future event backbone seed arm",
            "byGroup": "rate group backbone seed arm field",
            "byRate": "rate backbone seed arm field",
            "difference/interval": "backbone seed control minus hidden [low/high]",
            "passed": "backbone seed relation/time/unique",
        },
    }
    return doc, {
        "worlds": w,
        "states": states,
        "strings": text,
        "labels": y,
        "byGroup": bygroup,
        "byRate": byrate,
        "overall": means,
        "loss": loss,
        "difference": diff,
        "interval": ci,
        "passed": passed,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    source.store_results(*report(parser.parse_args().collect), DEST, KEYS)
