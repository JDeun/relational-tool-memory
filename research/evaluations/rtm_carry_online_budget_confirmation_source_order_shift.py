"""R5714. Score stale-link forecasts and the known-rate comparator."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_stale as frozen
from rtm_carry_online_budget_confirmation_source_order_rewire_oracle import oracle

source, check = frozen.source, frozen.check
four, transfer = frozen.distance.four, frozen.transfer
tools = frozen.tools
REG = frozen.REG
SEAL = "06357020be8918f462b7a5660587aa71f4699411"
LOCK = "080e617dae8325d5f69a09b78e50261367c282aa20887b22d3b764dad0590e1f"
DEST = check.ROOT / "rtm-autoresearch-5714-confirmation-source-order_shift.json"
RAW = DEST.with_suffix(".npz")
ARMS, PRICE = frozen.ARMS, four.PRICE
RATES = np.arange(101) / 100
SCHEMES = ("independent", "coupled")
FIELDS = ("before", "after", "check", "loss", "corrupted", "restored", "top")
KEYS = (
    "run",
    "registration",
    "seal",
    "source",
    "arms",
    "names",
    "price",
    "seeds",
    "fields",
    "schemes",
    "threshold",
)
EPS = 0.001


def weights(r):
    return np.array([[(1 - r) ** 2, r * (1 - r), r * (1 - r), r * r], [1 - r, 0, 0, r]])


def evidence(v):
    """Classify only the selected replies for the two possible oracle actions."""
    c = v["classes"]
    active = c[:, 0] != c[:, 5]
    hist = (c[:, 1:3] == c[:, 0:1]).argmax(-1)
    sent = np.full((len(c), 2), -1, np.int8)
    for j, k in enumerate(("exact", "opposite")):
        action = v["action"][:, 0, 0, ARMS.index(k)]
        i = np.flatnonzero(active)
        peer, pair = action[i].T
        np.testing.assert_array_equal(peer, hist[i] ^ j)
        bit = transfer.CODES[c[i, 1 + peer], pair]
        ref = transfer.CODES[c[i, 5], pair]
        if np.any(bit == ref):
            raise ValueError("Uninformative query")
        resp = v["reply"][i, peer, pair]
        choices = np.array(frozen.OPTIONS)[pair]
        if not (resp[:, None] == choices).any(-1).all():
            raise ValueError("Missing response")
        sent[i, j] = resp == choices[np.arange(len(i)), ref]
    return sent


def validate(v, y):
    w = np.array(frozen.provider.worlds())
    if len(w) != frozen.N or len(np.unique(w, axis=0)) != len(w):
        raise ValueError("Exhaustive design required")
    np.testing.assert_array_equal(w[:, :6], np.repeat(tools.worlds(), 4, axis=0))
    np.testing.assert_array_equal(
        w[:, 6:], np.tile(list(np.ndindex(2, 2)), (transfer.N, 1))
    )
    x, b, z, s, t, mode, fs, ft = w.T
    c = v["classes"]
    want = np.column_stack(
        (
            x,
            *[np.where(j == i, x, b) for j in (s, t) for i in range(2)],
            np.where(mode == 0, x, z),
        )
    )
    np.testing.assert_array_equal(c, want)
    moved = (mode == 2)[:, None]
    expected = np.where(
        moved & ((t ^ ft)[:, None] == np.arange(2)), z[:, None], c[:, 3:5]
    )
    np.testing.assert_array_equal(y, expected)
    sent = evidence(v)
    np.testing.assert_array_equal(
        sent, np.where((mode > 0)[:, None], moved & (fs[:, None] == np.arange(2)), -1)
    )
    return w, sent


def reference(c, sent, y, law):
    # Evaluate the oracle using the recorded response for its own action.
    active = c[:, 0] != c[:, 5]
    old_link = (c[:, 3:5] == c[:, :1]).argmax(-1)
    labels = y[np.arange(len(c))[:, None], old_link[:, None] ^ np.arange(2)]
    target = (labels == c[:, 5:6]) & active[:, None]
    values = np.empty((*law.shape[:2], 2))
    beliefs = np.empty((*law.shape[:2], 3, 2))
    for i, j in np.ndindex(*law.shape[:2]):
        act, prior, neg, pos, risk = oracle(RATES[j], bool(i))
        beliefs[i, j] = [prior, neg, pos]
        if act < 0:
            pred = np.broadcast_to(prior, target.shape)
        else:
            pred = np.where(sent[:, act, None] == 1, pos, neg)
        losses = active * (((pred - target) ** 2).sum(-1) + (act >= 0) * PRICE)
        measured = losses.reshape(-1, 4).mean(0) @ law[i, j]
        if abs(measured - 2 * risk / 3) > 1e-10:
            raise ArithmeticError("Oracle disagreement")
        values[i, j] = act, measured
    return values, beliefs


def crossing(delta):
    # Strictly larger by at least the registered margin, in every model/seed.
    hits = np.flatnonzero((delta >= EPS - 1e-12).all(axis=(1, 2)))
    return int(hits[0]) if len(hits) else None


def summarize(loss, risk):
    # loss axes: scheme rate backbone seed arm
    diff = loss[..., 0] - loss[..., ARMS.index("tie")]
    advantage = loss[..., 1] - loss[..., 0]
    gaps = loss[..., 8:] - risk[..., None, None, None]
    if (loss - risk[..., None, None, None]).min() < -1e-10:
        raise ValueError("Lower bound violated")
    maxima = gaps.max(axis=(0, 1, 2, 3))
    return {
        "firstWorsePct": [crossing(d) for d in diff],
        "twoWeightMaxAdvantage": float(advantage.max()),
        "twoWeightMaxDifference": float(abs(advantage).max()),
        "beatsTwoWeights": bool((advantage >= EPS).any()),
        "fixedWorstGap": maxima.tolist(),
        "fixedWithin": bool((maxima <= EPS + 1e-12).any()),
        "bestWorstFixedPct": int(frozen.GRID[maxima.argmin()]),
        "minWorstGap": float(maxima.min()),
    }


def report(collect=False):
    source.prev.verify(frozen.DEST, LOCK)
    if collect and (DEST.exists() or RAW.exists()):
        raise FileExistsError("Replay saved targets")
    if frozen.seal() != LOCK:
        raise ValueError("Changed forecast")
    with np.load(frozen.RAW) as f:
        v = {k: f[k] for k in frozen.FIELDS}
    if collect:
        server = frozen.provider.Provider(outcomes=True)
        text = np.asarray([server.targets(i) for i in range(frozen.N)])
    else:
        with np.load(RAW) as f:
            text = f["strings"]
    y = np.array(
        [[transfer.decode(tools.CH[2], t) for t in row] for row in text], np.int8
    )
    w, sent = validate(v, y)
    c = v["classes"]
    old, now = c[:, 3:5], c[:, 5]
    a, top = four.sparse_score(v["after"], old, now, y)
    before = four.sparse_score(v["before"], old, now, y)[0]
    wrong = four.sparse_score(v["corrupted"], old[:, ::-1], now, y)[0]
    restored = four.sparse_score(v["restored"], old, now, y)[0]
    fee = v["action"][..., 0] >= 0
    val = np.stack((before, a, fee, a + fee * PRICE, wrong, restored, top), axis=-1)
    np.testing.assert_allclose(a, restored, atol=1e-10, rtol=0)
    source.prev.verify(four.DEST, frozen.distance.LOCK)
    with np.load(four.RAW) as f:
        np.testing.assert_array_equal(text[::4], f["strings"])
        base = f["scores"]
        for j, name in enumerate(ARMS[:8]):
            if name == "opposite":
                continue
            idx = four.ARMS.index("hidden" if j == 1 else name)
            np.testing.assert_allclose(
                val[::4, :, :, j], base[:, :, :, idx, :7], atol=1e-10, rtol=0
            )
    law = np.stack([weights(r) for r in RATES], axis=1)
    stats = val.reshape(-1, 4, *val.shape[1:]).mean(0)
    curve = np.einsum("crf,fbsak->crbsak", law, stats)
    ref, beliefs = reference(c, sent, y, law)
    loss = curve[..., 3]
    gates = summarize(loss, ref[..., 1])
    np.testing.assert_allclose(loss[..., 3], 0.25, atol=1e-10, rtol=0)
    theoretical = 0.04 + np.stack((RATES + 2 * RATES * (1 - RATES), RATES)) / 3
    np.testing.assert_allclose(
        loss[..., 2],
        np.broadcast_to(theoretical[:, :, None, None], loss[..., 2].shape),
        atol=1e-10,
        rtol=0,
    )
    doc = {
        "run": 5714,
        "registration": REG,
        "source": LOCK,
        "seal": SEAL,
        "arms": ARMS,
        "price": PRICE,
        "names": transfer.frozen.NAMES,
        "seeds": frozen.shared.live.SEEDS,
        "schemes": SCHEMES,
        "threshold": EPS,
        "fields": FIELDS,
        "environments": len(w),
        "nativeTargets": y.size,
        "repeatedTargets": y[::4].size,
        "scoreRestoreMax": float(abs(restored - a).max()),
        "gates": gates,
        "zeroShiftExactMatch": True,
        "axes": {
            "worlds": "x y z sentinel target mode sentinelFlip targetFlip, scoring only",
            "strings/labels": "two current outputs and their order ids",
            "evidence": "historical then alternate sentinel changed, -1 if anchor stable",
            "scores": "environment backbone seed arm field",
            "byFlip": "00 01 10 11 then backbone seed arm field",
            "curve": "scheme rate backbone seed arm field",
            "oracle": "scheme rate action/loss, -1 skip, 0 historical, 1 alternate",
            "beliefs": "scheme rate prior/negative/positive target in historical order",
            "weights": "scheme rate flip",
        },
    }
    return doc, {
        "strings": text,
        "labels": y,
        "worlds": w,
        "evidence": sent,
        "scores": val,
        "byFlip": stats,
        "curve": curve,
        "oracle": ref,
        "beliefs": beliefs,
        "weights": law,
        "rates": RATES,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    source.store_results(*report(parser.parse_args().collect), DEST, KEYS)
