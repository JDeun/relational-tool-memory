"""R5717. Freeze partially coupled forecasts using only completed historical pairs."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_feedback as feedback
import rtm_carry_online_budget_confirmation_source_order_partial as provider

bound = feedback.bound
frozen = bound.frozen
tools, transfer = frozen.tools, frozen.transfer
source, check = bound.source, bound.check
REG = "e0cd062c4fc55c13b598480e803b5ac35fefdc3d"
LOCK = "1b1fafbd4d9b0f0ec4939236317a6e8ea08c634f25494e8bc4f0a4d43c789111"
DEST = check.ROOT / "rtm-autoresearch-5717-confirmation-source-order_paired.json"
RAW = DEST.with_suffix(".npz")
ARMS = ("hidden", "jointOff", "direct", "twoWeights", "exact", "last", "fixed")
CH = provider.CH
GRID = np.arange(101) / 100
N = 1024
K = 32
KEYS = (
    "run",
    "registration",
    "source",
    "arms",
    "names",
    "seeds",
    "characters",
    "price",
    "models",
    "simulation",
)
FIELDS = ("observations", "past", "replies")


def agreement(parts):
    # Table lookup in the already validated paired-block read. The second
    # track is the completed target direction, first is the sentinel.
    f = parts[:, :, [0, 5, 3]]
    logits = f - f[..., [1, 0, 3, 2]]
    a = np.exp(-np.logaddexp(0, -logits))
    w = frozen.distance.weights(parts[:, :, :1])
    cost = w[..., [0, 0, 1, 1]] * np.array([1, -1, -1, 1])
    simple = np.exp(-np.logaddexp(0, -cost))
    exact = np.broadcast_to([1.0, 0.0, 0.0, 1.0], simple.shape)
    return np.concatenate((a, simple, exact, exact, np.full_like(exact, 0.5)), axis=2)


def decode(strings, ch):
    values, idx = np.unique(strings, return_inverse=True)
    lut = np.array([transfer.decode(ch, s) for s in values], np.int8)
    return lut[idx.reshape(strings.shape)]


def prepare(c):
    # An informative diagnostic bit of the historically linked sentinel.
    old = c[..., 0]
    now = c[..., 5]
    if not (
        (c[..., 1:5] == old[..., None]).reshape(*old.shape, 2, 2).sum(-1) == 1
    ).all():
        raise ValueError("Expected one match per pair")
    peer = (c[..., 1:3] == old[..., None]).argmax(-1)
    hist = (c[..., 3:5] == old[..., None]).argmax(-1)
    pair = (transfer.CODES[old] != transfer.CODES[now]).argmax(-1)
    active = old != now
    return active, peer, pair, hist


def responses(c, act, reply):
    active, _peer, pair, _hist = act
    if not np.array_equal(active, reply != ""):
        raise ValueError("Violation of query budget")
    choices = np.array(tools.options(CH[1]))[pair]
    if not (reply[active, None] == choices[active]).any(-1).all():
        raise ValueError("Invalid reply")
    bit = np.take_along_axis(transfer.CODES[c[..., 5]], pair[..., None], axis=-1)[
        ..., 0
    ]
    return active & ((reply == choices[..., 1]) == bit)


def completed(c, y, yes):
    # A row is informative about dependence only when a target actually changed.
    active, _, _, hist = prepare(c)
    moved = (y == c[..., 5:6]) & active[..., None]
    shared = moved.any(-1)
    if (
        (moved.sum(-1) > 1).any()
        or not ((y == c[..., 3:5]) | moved).all()
        or (yes & ~shared).any()
    ):
        raise ValueError("Invalid confirmed outcome")
    return np.where(
        shared, 2 * (~yes).astype(np.int8) + (moved.argmax(-1) != hist), -1
    ).astype(np.int8)


def update(records, table):
    if records.ndim != 2 or not np.isin(records, [-1, 0, 1, 2, 3]).all():
        raise ValueError("Invalid archive")
    counts = np.stack([(records == j).sum(1) for j in range(4)], -1)
    # Equal-direction histories are exchangeable. Multiply the same factors
    # as an online update without dividing by zero when lambda=1 is rejected.
    likelihood = 1 + (2 * table[..., None] - 1) * GRID
    prob = np.ones((len(records), *table.shape[:3], len(GRID)))
    for j in range(4):
        prob *= likelihood[..., j, :][None] ** counts[:, j, None, None, None, None]
    idx = ARMS.index("last")
    last = (records != -1)[:, ::-1].argmax(-1)
    recent = records[np.arange(len(records)), records.shape[1] - 1 - last]
    prob[:, :, :, idx] = np.where(
        (recent >= 0)[:, None, None, None],
        np.take(likelihood[:, :, idx], recent, axis=2).transpose(2, 0, 1, 3),
        1.0,
    )
    prob /= prob.sum(-1, keepdims=True)
    mean = prob @ GRID
    if not np.isfinite(mean).all():
        raise ArithmeticError("Posterior failure")
    return mean


def repair(records, parts, means):
    bad = records.copy()
    i = np.flatnonzero((records >= 0).any(-1))
    j = (records[i] >= 0).argmax(-1)
    bad[i, j] ^= 1
    wrong = update(bad, agreement(parts))
    bad[i, j] = records[i, j]
    restored_parts = parts.copy()
    restored_parts[:, :, 0] = parts[:, :, -1]
    restored = update(bad, agreement(restored_parts))
    np.testing.assert_allclose(restored, means, atol=1e-10, rtol=0)
    return wrong, restored


def decisions(active, means):
    # Conditional improvement in mean two-target Brier before the query fee.
    gain = 1 / 24 + means**2 / 6
    return active[:, :, None, None, None] & (gain[:, None] > bound.shifted.PRICE)


def forecast(hist, yes, active, means, ask):
    # Never condition a skip on a diagnostic response.
    if not np.array_equal(ask, decisions(active, means)):
        raise ValueError("Action mismatch")
    sign = np.where(hist[..., None] == np.arange(2), 1.0, -1.0)[
        :, :, None, None, None, :
    ]
    z = means[:, None, ..., None] * sign
    mask = ask[..., None]
    hit = mask & yes[:, :, None, None, None, None]
    prior = active[:, :, None, None, None, None] * 0.25
    return np.where(hit, (1 + z) / 2, np.where(mask, (1 - z) / 6, prior))


def report(collect=False):
    source.prev.verify(feedback.DEST, LOCK)
    parts, _ = frozen.shared.inputs()
    if collect:
        if RAW.exists() or DEST.exists():
            raise FileExistsError("Replay existing archive")
        server = provider.Provider()
        obs = np.asarray([server.history(i) for i in range(N * 2 * K)]).reshape(
            N, 2 * K, 6
        )
        reply = np.full((N, 2 * K), "", dtype="U16")
    else:
        with np.load(RAW) as f:
            obs, past, reply = [f[k] for k in FIELDS]
    c = decode(obs, CH[0])
    active, peer, pair, hist = prepare(c)

    def probe(start, stop):
        if collect:
            for i, j in np.argwhere(active[:, start:stop]):
                j += start
                reply[i, j] = server.probe(
                    int(i * 2 * K + j), int(peer[i, j]), int(pair[i, j])
                )
        chunk = c[:, start:stop]
        return responses(chunk, prepare(chunk), reply[:, start:stop])

    prev = probe(0, K)
    if collect:
        past = np.array(
            [[server.targets(i * 2 * K + j) for j in range(K)] for i in range(N)]
        )
    records = completed(c[:, :K], decode(past, CH[2]), prev)
    table = agreement(parts)
    means = update(records, table)
    wrong, fixed = repair(records, parts, means)
    live = active[:, K:]
    ask = decisions(live, means)
    if not np.array_equal(ask.any(axis=(2, 3, 4)), live):
        raise ValueError("Check union")
    np.testing.assert_array_equal(ask, decisions(live, fixed))
    yes = probe(K, 2 * K)
    post = forecast(hist[:, K:], yes, live, means, ask)
    restored = forecast(hist[:, K:], yes, live, fixed, ask)
    np.testing.assert_allclose(post, restored, atol=1e-10, rtol=0)
    doc = {
        "run": 5717,
        "registration": REG,
        "source": LOCK,
        "arms": ARMS,
        "names": transfer.frozen.NAMES,
        "seeds": frozen.shared.live.SEEDS,
        "models": frozen.shared.LIVE,
        "price": bound.shifted.PRICE,
        "characters": CH,
        "simulation": provider.SEED,
        "blocks": N,
        "completed": N * K,
        "forecasts": N * K,
        "historyChecks": int(active[:, :K].sum()),
        "confirmed": int((records >= 0).sum()),
        "testCheckUnion": int(live.sum()),
        "testsOpened": 0,
        "restoration": float(abs(restored - post).max()),
        "checks": ask.sum((0, 1)).tolist(),
        "axes": {
            "observations/classes": "block, episode (32 past then 32 future), old 5 + current anchor",
            "past": "block, completed episode, target output",
            "replies/peer/pair": "block, episode, blank reply when skipped",
            "records": "block, past episode, 2*sentinel flip + target flip or -1 when not confirmed shared",
            "table": "backbone seed arm direction pair 00 01 10 11",
            "means/wrong/fixed": "block backbone seed arm estimated dependence",
            "ask": "block future episode backbone seed arm",
            "post": "as ask, then target probability of new anchor class, rest on own old class",
        },
    }
    return doc, {
        "observations": obs,
        "classes": c,
        "past": past,
        "replies": reply,
        "peer": np.where(active, peer, -1).astype(np.int8),
        "pair": np.where(active, pair, -1).astype(np.int8),
        "records": records,
        "table": table,
        "means": means,
        "wrong": wrong,
        "fixed": fixed,
        "ask": ask,
        "post": post,
    }


def seal(collect=False):
    source.store_results(*report(collect), DEST, KEYS)
    return check.sha(DEST)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    seal(parser.parse_args().collect)
