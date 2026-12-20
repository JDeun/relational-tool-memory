"""R5710. Forecast a fourth stage without retraining or opening any targets."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_four as tools
import rtm_carry_online_budget_confirmation_source_order_replay as previous
from rtm_carry_online_budget_confirmation_source_order_four_audit import audit

frozen, source, check = previous.frozen, previous.source, previous.check
REG = previous.REG
LOCK = "e9a6843585f2c2be54e314f1a2f81b1f955851d060d592791a626db219799824"
DEST = check.ROOT / "rtm-autoresearch-5710-confirmation-source-order_transfer.json"
RAW = DEST.with_suffix(".npz")
N = 2304
ARMS = frozen.ARMS
SHAPE = frozen.SHAPE
CH = tools.CH
CODES = np.array(
    [
        [int(order.index(a) < order.index(b)) for a, b in tools.PAIRS]
        for order in tools.ORDERS
    ],
    np.int8,
)
LOOKUP = {tuple(x): i for i, x in enumerate(CODES)}
FIELDS = (
    "observations",
    "classes",
    "link",
    "action",
    "reply",
    "before",
    "after",
    "shared",
    "corrupted",
    "restored",
)


def decode(ch, text):
    key = tools.decode(ch, text.split("|"))
    if key not in LOOKUP:
        raise ValueError("Cyclic precedence")
    return LOOKUP[key]


def links(parts, bias, old, restore=False):
    pairs = np.stack((np.broadcast_to(old[0], old[1:].shape), old[1:]), axis=1)
    logits = previous.logits(parts, bias, pairs).reshape(2, 3, 9, 2, 2)
    h = logits[:, :, :7].copy()
    if restore:
        h[:, :, 0] = logits[:, :, -1]
    q = np.exp(h - h.max(-1, keepdims=True))
    q /= q.sum(-1, keepdims=True)
    exact = (old[1:] == old[:1]).all(-1).astype(float).reshape(2, 2)
    if not (exact.sum(-1) == 1).all():
        raise ValueError("Missing reference link")
    known = np.broadcast_to(exact, (2, 3, 1, 2, 2))
    return np.concatenate((q, known, np.full_like(known, 0.5), q[:, :, :1]), axis=2)


def state(old, current, link, action, replies, verify):
    before = np.full(SHAPE, 0.5 if (current != old[0]).any() else 0.0)
    mass = before.copy()
    bits = np.full(SHAPE, -1, np.int8)
    for (peer, pair), text in replies.items():
        bit = tools.options(CH[1])[pair].index(text)
        use = (action == [peer, pair]).all(-1)
        bits[use] = bit
        p = link[..., 0, peer][use]
        mass[use] = 1.0 if bit != old[1 + peer, pair] else (1 - p) / (2 - p)
    if not np.array_equal(bits >= 0, action[..., 0] >= 0):
        raise ValueError("Incomplete probe read")
    prior = before[..., None] * link[..., 1, :]
    after = mass[..., None] * link[..., 1, :]
    if verify:
        # The no-probe comparator is deliberately not optimized.
        keep = np.broadcast_to(np.arange(len(ARMS)) != len(ARMS) - 1, SHAPE)
        a, b = audit(old, current, link[keep], action[keep], bits[keep])
        np.testing.assert_allclose(a, prior[keep], rtol=0, atol=1e-10)
        np.testing.assert_allclose(b, after[keep], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(after[~keep], prior[~keep])
        np.testing.assert_array_equal(prior[:, :, 0], prior[:, :, -1])
    return prior, after, mass


def predict(model, obs, fetch):
    # Store a sparse 24-way distribution. Each target can either keep its
    # observed old class or take the present reference class.
    ids = np.array([decode(CH[0], t) for t in obs], np.int8)
    if ids.shape != (6,):
        raise ValueError("Expected five old endpoints and current anchor")
    old, current = CODES[ids[:5]], CODES[ids[5]]
    link = links(*model, old)
    action = frozen.decisions(old, current, link)
    asked = set(map(tuple, action.reshape(-1, 2))) - {(-1, -1)}
    replies = {(p, k): fetch(int(p), int(k)) for p, k in sorted(asked)}
    before, after, mass = state(old, current, link, action, replies, True)
    reply = np.full((2, 6), "", dtype="U16")
    for key, text in replies.items():
        reply[key] = text
    ledger = dict(enumerate(obs))
    ledger[3], ledger[4] = ledger[4], ledger[3]

    def reread(repaired):
        x = CODES[[decode(CH[0], ledger[i]) for i in range(5)]]
        val = links(*model, x, repaired)
        np.testing.assert_array_equal(frozen.decisions(x, current, val), action)
        return state(x, current, val, action, replies, False)[1]

    corrupted = reread(False)
    for k in (3, 4):
        ledger[k] = obs[k]
    restored = reread(True)
    np.testing.assert_allclose(restored, after, rtol=0, atol=1e-8)
    return {
        "observations": np.array(obs),
        "classes": ids,
        "link": link,
        "action": action,
        "reply": reply,
        "before": before,
        "after": after,
        "shared": mass,
        "corrupted": corrupted,
        "restored": restored,
    }


def capture(model):
    server = tools.Provider()
    if len(tools.worlds()) != N:
        raise ValueError("Unexpected size")
    rows = []
    for i in range(N):
        rows.append(
            predict(model, server.history(i), lambda p, k, i=i: server.probe(i, p, k))
        )
        if (i + 1) % 576 == 0:
            print("forecast", i + 1, flush=True)
    return {k: np.stack([x[k] for x in rows]) for k in FIELDS}


def replay(model, v):
    for i in range(N):

        def fetch(p, k, i=i):
            text = v["reply"][i, p, k]
            if not text:
                raise ValueError("Absent response")
            return str(text)

        row = predict(model, v["observations"][i], fetch)
        for k in FIELDS:
            np.testing.assert_array_equal(row[k], v[k][i])


def report(collect):
    source.prev.verify(previous.DEST, LOCK)
    model = previous.inputs()
    if collect:
        if RAW.exists() or DEST.exists():
            raise FileExistsError("Use replay of existing forecasts")
        v = capture(model)
    else:
        with np.load(RAW) as f:
            v = {k: f[k] for k in FIELDS}
    replay(model, v)
    requests = (v["action"][..., 0] >= 0).sum(0)
    doc = {
        "run": 5710,
        "registration": REG,
        "source": LOCK,
        "models": previous.LIVE,
        "arms": ARMS,
        "seeds": previous.live.SEEDS,
        "names": frozen.NAMES,
        "orders": tools.ORDERS,
        "characters": CH,
        "price": frozen.PRICE,
        "environments": N,
        "outputs": 2 * N,
        "calls": {"initial": 6 * N, "interventions": int((v["reply"] != "").sum())},
        "requests": requests.tolist(),
        "restoration": float(abs(v["after"] - v["restored"]).max()),
        "axes": {
            "observations": "environment by old endpoints 0-4 and current anchor",
            "classes": "same, class ID in orders",
            "link": "environment backbone seed arm sentinel/target linked index probability",
            "reply": "environment sentinel bit, blank if unused",
            "action": "environment backbone seed arm sentinel and bit, -1 when skipped",
            "shared": "posterior shared event mass",
            "after": "environment backbone seed arm target probability on classes[5], remaining on classes[3+target]",
            "before": "as after before inspection",
            "corrupted": "as after with old classes[4-target]",
            "restored": "as after following correction",
        },
    }
    return doc, v


def seal(collect=False):
    source.store_results(
        *report(collect),
        DEST,
        (
            "run",
            "registration",
            "source",
            "models",
            "arms",
            "seeds",
            "names",
            "orders",
            "characters",
            "price",
        ),
    )
    return check.sha(DEST)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    seal(parser.parse_args().collect)
