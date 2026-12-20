"""R5713. Freeze decisions and forecasts before shifted target calls."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_distance as distance
import rtm_carry_online_budget_confirmation_source_order_rewire as provider

source, check = distance.source, distance.check
transfer, shared = distance.transfer, distance.shared
tools, CH = transfer.tools, transfer.CH
REG = "9ebcd46d7f05757d3b7397773352a2c6cc587ac2"
LOCK = "0ac693dd61c108bdec3a1135fb512f31d4b61ca44f5f5b0cdfa2972a3a8ebf1b"
DEST = check.ROOT / "rtm-autoresearch-5713-confirmation-source-order_stale.json"
RAW = DEST.with_suffix(".npz")
N = 4 * transfer.N
GRID = tuple(range(50, 101, 5))
ARMS = (
    "hidden",
    "twoWeights",
    "exact",
    "tie",
    "noProbe",
    "opposite",
    "jointOff",
    "direct",
    *(f"fixed{p}" for p in GRID),
)
OPTIONS = tools.options(CH[1])
FIELDS = (
    "observations",
    "classes",
    "link",
    "action",
    "reply",
    "before",
    "after",
    "corrupted",
    "restored",
)
KEYS = (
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
)


def policies(model, old, restore=False):
    """One observed history. No access to world, outcome or shift rate."""
    q = transfer.links(*model, old, restore)
    w = distance.weights(model[0][:, :, :1])
    simple = distance.compare(w, old[None])[0, :, :, 0]
    exact = q[:, :, 7]
    fixed = [np.where(exact == 1, p / 100, 1 - p / 100) for p in GRID]
    return np.stack(
        (
            q[:, :, 0],
            simple,
            exact,
            q[:, :, 8],
            q[:, :, 9],
            1 - exact,
            q[:, :, 5],
            q[:, :, 3],
            *fixed,
        ),
        2,
    )


def select(old, now, link):
    actions = distance.choose(old, now, link).astype(np.int8)
    actions[:, :, :, ARMS.index("noProbe")] = -1
    return actions


def solicit(action, fetch):
    replies = np.full((len(action), 2, 6), "", dtype="U16")
    for i, row in enumerate(action):
        for peer, k in sorted(set(map(tuple, row.reshape(-1, 2))) - {(-1, -1)}):
            text = fetch(i, int(peer), int(k))
            if text not in OPTIONS[k]:
                raise ValueError("Invalid probe")
            replies[i, peer, k] = text
    return replies


def audit_rows(old, now, link, act, reply, before, after):
    # All equal observations have equal decisions. Check each distinct history
    # and reply combination against an independent eight-state calculation.
    keep = np.broadcast_to(
        np.arange(len(ARMS)) != ARMS.index("noProbe"), act.shape[1:-1]
    )
    seen = set()
    for i in range(len(old)):
        key = (old[i].tobytes(), now[i].tobytes(), reply[i].tobytes())
        if key in seen:
            continue
        seen.add(key)
        choices = act[i][keep]
        bits = np.full(len(choices), -1, dtype=int)
        for j, k in np.argwhere(reply[i] != ""):
            bits[(choices == [j, k]).all(-1)] = OPTIONS[k].index(reply[i, j, k])
        a, b = transfer.audit(old[i], now[i], link[i][keep], choices, bits)
        np.testing.assert_allclose(a, before[i][keep], atol=1e-10, rtol=0)
        np.testing.assert_allclose(b, after[i][keep], atol=1e-10, rtol=0)
    return len(seen)


def predict(model, obs, fetch):
    # Deduplicate only equal observed strings. Selection never sees replies.
    strings, idx = np.unique(obs, return_inverse=True)
    ids = np.asarray([transfer.decode(CH[0], t) for t in strings], np.int8)[
        idx.reshape(obs.shape)
    ]
    unique, inv = np.unique(ids[:, :5], axis=0, return_inverse=True)
    codes = transfer.CODES[unique]
    old, now = codes[inv], transfer.CODES[ids[:, 5]]

    def read(values, repair=False):
        return np.stack([policies(model, h, repair) for h in values])[inv]

    link = read(codes)
    act = select(old, now, link)
    reply = solicit(act, fetch)
    before, after = distance.forecasts(old, now, link, act, reply, OPTIONS)

    def reread(records, repair):
        alt = read(records, repair)
        np.testing.assert_array_equal(select(records[inv], now, alt), act)
        return distance.forecasts(records[inv], now, alt, act, reply, OPTIONS)[1]

    damaged = codes[:, [0, 1, 2, 4, 3]]
    corrupted = reread(damaged, False)
    fixed = damaged.copy()
    fixed[:, 3:] = codes[:, 3:]
    restored = reread(fixed, True)
    np.testing.assert_allclose(restored, after, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(before[..., 4, :], after[..., 4, :])
    np.testing.assert_array_equal(before[..., 4, :], before[..., 0, :])
    n = audit_rows(old, now, link, act, reply, before, after)
    return dict(
        zip(
            FIELDS,
            (obs, ids, link, act, reply, before, after, corrupted, restored),
            strict=True,
        )
    ), n


def reference(v):
    # Reproduction is checked after forecasts. R5710 labels are never read.
    source.prev.verify(transfer.DEST, distance.four.LOCK)
    with np.load(transfer.RAW) as original:
        for k in ("observations", "classes"):
            np.testing.assert_array_equal(v[k], np.repeat(original[k], 4, axis=0))
        for k in ("action", "link", "before", "after", "restored", "corrupted"):
            a = v[k]
            b = original[k]
            if k in ("action", "link", "before"):
                for i in range(1, 4):
                    np.testing.assert_array_equal(a[::4], a[i::4])
                np.testing.assert_array_equal(a[4::12], a[8::12])
            for j, name in enumerate(ARMS[:8]):
                if name == "opposite":
                    continue
                src = transfer.ARMS.index("hidden" if j == 1 else name)
                np.testing.assert_allclose(
                    a[::4, :, :, j], b[:, :, :, src], rtol=0, atol=1e-10
                )
    changed = v["classes"][:, 0] != v["classes"][:, 5]
    np.testing.assert_array_equal(
        (v["reply"] != "").sum(-1), np.repeat(changed[:, None], 2, axis=1)
    )


def report(collect=False):
    source.prev.verify(distance.DEST, LOCK)
    model = shared.inputs()
    if collect:
        if DEST.exists() or RAW.exists():
            raise FileExistsError("Replay existing data")
        server = provider.Provider()
        obs = np.asarray([server.history(i) for i in range(N)])
        fetch = server.probe
    else:
        with np.load(RAW) as f:
            obs, reply = f["observations"], f["reply"]

        def fetch(i, j, k):
            return reply[i, j, k]

    v, n = predict(model, obs, fetch)
    reference(v)
    doc = {
        "run": 5713,
        "registration": REG,
        "source": LOCK,
        "models": shared.LIVE,
        "seeds": shared.live.SEEDS,
        "names": transfer.frozen.NAMES,
        "price": distance.four.PRICE,
        "arms": ARMS,
        "orders": tools.ORDERS,
        "characters": CH,
        "environments": N,
        "outputs": 2 * N,
        "auditedObservablePatterns": n,
        "calls": {
            "historyOutputs": N * 6,
            "distinctInterventions": int((v["reply"] != "").sum()),
            "targets": 0,
        },
        "requests": (v["action"][..., 0] >= 0).sum(0).tolist(),
        "restoration": float(abs(v["restored"] - v["after"]).max()),
        "axes": {
            "observations": "five old and current anchor strings per environment",
            "classes": "observations as order ids",
            "link": "environment backbone seed arm sentinel/target endpoint",
            "action": "environment backbone seed arm peer/pair, -1 if skipped",
            "reply": "environment peer pair, blank unless requested by some arm",
            "before/after/restored": "environment backbone seed arm target, mass on current anchor, rest on old target",
            "corrupted": "as after with reversed old target identities",
        },
    }
    return doc, v


def seal(collect=False):
    source.store_results(*report(collect), DEST, KEYS)
    return check.sha(DEST)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    seal(parser.parse_args().collect)
