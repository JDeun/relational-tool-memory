"""R5705. Choose one diagnostic intervention, then seal every output distribution."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_data as data
import rtm_carry_online_budget_confirmation_source_order_live as live
from rtm_carry_online_budget_confirmation_source_fusion_score import REVISIONS
from rtm_carry_online_budget_confirmation_source_order_cause_audit import audit

native, provider, check, source = data.native, data.provider, data.check, data.source
REG = data.REG
TRAIN = "23b887e9028daca40fc71bda82256bca9be833d5"
LOCK = "d720a9cbdc9279427694abef0ac1cd21b3fcd3b39f4ae1ef0eb567e5a63337fb"
LIVE = (
    "d1a52d4c74b1a77865b3598851128d5404e36de2564bb1fa725f8972a4b1b647",
    "fe6531f168c244a0053ee0f431eba2e2fd6cd056ba1e0283b206ccafbd21ed31",
)
DEST = check.ROOT / "rtm-autoresearch-5705-confirmation-source-order_forecast.json"
RAW = DEST.with_suffix(".npz")
NAMES = ("qwen", "gemma")
ARMS = (*live.ARMS[:7], "exact", "tie", "noProbe")
PRICE = 0.06
N = 576
CH = provider.CH["test"]
ENC = data.CODES @ [4, 2, 1]
SHAPE = (2, 3, len(ARMS))
K = ARMS.index("exact")


def read(index):
    name = NAMES[index]
    path = (
        check.ROOT
        / f"rtm-autoresearch-{5703 + index}-confirmation-source-order_live-{name}.json"
    )
    source.prev.verify(path, LIVE[index])
    doc = json.loads(path.read_text())
    v = doc["live"]
    if (
        v["backbone"] != name
        or v["revision"] != REVISIONS[index]
        or v["ordinary"] != [6, 0]
        or v["threads"] != 4
        or v["calibration"] != 550901
        or not 0 <= v["legacy"] < 1e-8
    ):
        raise ValueError("Incompatible frozen block")
    kinds = {"hidden", "preMLP", "coefficients", "write"}
    for k, keys in (
        ("cache", kinds),
        ("full", {"hidden", "preMLP"}),
        ("off", {"experienceOff", "relationOff"}),
    ):
        for suffix, tol in (("Raw", 1e-8), ("Normalized", 1e-7)):
            table = v[k + suffix]
            if set(table) != keys or not all(0 <= x < tol for x in table.values()):
                raise ArithmeticError("Block audit failed")
    if set(v["gradient"]) != kinds or not all(
        0 <= r["relative"] < 1e-5 and min(r["norm"]) > 0 for r in v["gradient"].values()
    ):
        raise ArithmeticError("Gradient audit failed")
    with np.load(path.with_suffix(".npz")) as f:
        for key, val in {
            "name": name,
            "registration": REG,
            "source": live.LOCK,
            "run": 5703 + index,
            "seeds": live.SEEDS,
            "methods": live.METHODS,
            "arms": live.ARMS,
            "steps": 96,
        }.items():
            np.testing.assert_array_equal(f[key], val)
            np.testing.assert_array_equal(doc[key], val)
        np.testing.assert_array_equal(f["catalog"], data.CATALOG)
        z, h, x = f["writes"], f["features"], f["logits"]
        if x.shape != (3, 9, 36) or not np.isfinite(x).all():
            raise ValueError("Bad outputs")
        c = np.concatenate((2 * data.CATALOG - 1, np.ones((36, 2, 1))), -1)
        for j in range(9):
            m = j if j < 5 else 0
            inputs = c.copy()
            if j == 7:
                inputs[:, 1] = inputs[
                    np.arange(36).reshape(6, 6)[:, [1, 2, 3, 4, 5, 0]].ravel(), 1
                ]
            expected = 0.15 * np.tanh(
                np.einsum("tji,sjih->sthj", inputs[:, ::-1], f["encoder"][:, m])
            )
            if j == 6:
                expected[..., 1] = 0
            np.testing.assert_allclose(z[:, j], expected, atol=1e-12, rtol=0)
            raw = z[:, j].reshape(3, 36, 16) / 0.1
            if j in (4, 5, 6):
                np.testing.assert_allclose(h[:, j], 0, atol=1e-8, rtol=0)
            if j == 3:
                a, b = raw[..., ::2], raw[..., 1::2]
                np.testing.assert_allclose(
                    h[:, j],
                    np.concatenate((a * b, (a + b) / 2**0.5), -1),
                    atol=1e-10,
                    rtol=0,
                )
            logits = (
                np.einsum(
                    "std,sd->st", np.concatenate((raw, h[:, j]), -1), f["weight"][:, m]
                )
                + f["bias"][:, m, None]
            )
            np.testing.assert_allclose(x[:, j], logits, atol=1e-9, rtol=0)
        np.testing.assert_allclose(x[:, 0], x[:, -1], atol=1e-8, rtol=0)
        return x


def links(table, old, restored=False):
    # Endpoint records only. No present observations or generator indices.
    rows = np.array([np.flatnonzero((data.CODES == row).all(-1)).item() for row in old])
    scores = table[..., rows[0] * 6 + rows[1:]].reshape(2, 3, 9, 2, 2)
    logits = scores[:, :, :7].copy()
    if restored:
        logits[:, :, 0] = scores[:, :, -1]
    p = np.exp(logits - logits.max(-1, keepdims=True))
    q = p / p.sum(-1, keepdims=True)
    direct = (rows[1:] == rows[0]).astype(float).reshape(2, 2)
    if not (direct.sum(-1) == 1).all():
        raise ValueError("Ambiguous direct match")
    exact = np.broadcast_to(direct, (2, 3, 1, 2, 2))
    return np.concatenate((q, exact, np.full_like(exact, 0.5), q[:, :, :1]), axis=2)


def decisions(old, current, link):
    if link.shape != (*SHAPE, 2, 2) or not ((link >= 0) & (link <= 1)).all():
        raise ValueError("Bad links")
    np.testing.assert_allclose(link.sum(-1), 1, atol=1e-13, rtol=0)
    actions = np.full((*SHAPE, 2), -1, np.int8)
    if np.array_equal(old[0], current):
        return actions
    for j in range(2):
        candidate = np.flatnonzero(old[1 + j] != current)
        if not len(candidate):
            raise ValueError("Changed anchor needs distinguishable order")
        p = link[..., 0, j]
        gain = 0.5 * (link[..., 1, :] ** 2).mean(-1) * p / (2 - p)
        use = (link[..., 0, :].argmax(-1) == j) & (gain > PRICE)
        use[..., -1] = False
        actions[use] = (j, int(candidate[0]))
    return actions


def posterior(old, current, link, actions, observations):
    before = np.full(SHAPE, 0.5 if np.any(old[0] != current) else 0.0)
    after = before.copy()
    for (peer, pair), bit in observations.items():
        use = (actions == [peer, pair]).all(-1)
        p = link[..., 0, peer][use]
        after[use] = 1.0 if bit != old[1 + peer, pair] else (1 - p) / (2 - p)

    def mix(mass):
        stay = (old[3:, None, :] == data.CODES).all(-1)
        new = (current == data.CODES).all(-1)
        switch = mass[..., None, None] * link[..., 1, :, None]
        prob = (1 - switch) * stay + switch * new
        np.testing.assert_allclose(prob.sum(-1), 1, rtol=0, atol=1e-13)
        return prob

    return mix(before), mix(after), after


def receipt(texts):
    row = np.array([data.decode(CH[0], s) for s in texts], np.int8)
    if row.shape != (6, 3):
        raise ValueError("Incomplete observations")
    return row[:5], row[5]


def predict(table, observations, request, *, verify=True):
    old, current = receipt(observations)
    link = links(table, old)
    action = decisions(old, current, link)
    distinct = set(map(tuple, action.reshape(-1, 2))) - {(-1, -1)}
    response = {(j, k): request(int(j), int(k)) for j, k in sorted(distinct)}
    options = native.options(CH[1])
    bits = {a: options[a[1]].index(s) for a, s in response.items()}
    before, after, mass = posterior(old, current, link, action, bits)
    if verify:
        for idx in np.ndindex(SHAPE):
            if idx[-1] == SHAPE[2] - 1:
                np.testing.assert_allclose(
                    before[idx], before[idx[:2] + (0,)], rtol=0, atol=1e-12
                )
                np.testing.assert_array_equal(before[idx], after[idx])
                continue
            pair = tuple(action[idx])
            first, last = audit(old, current, link[idx], pair, bits.get(pair, -1))
            if (
                max(
                    np.max(abs(first[:, ENC] - before[idx])),
                    np.max(abs(last[:, ENC] - after[idx])),
                )
                > 1e-10
            ):
                raise ArithmeticError("Disagreement with enumeration")
    # Swap provenance only for targets after observation. Reconstruct all
    # rows by stable tool ID, restoring without true order or target labels.
    ledger = dict(enumerate(observations))
    ledger[3], ledger[4] = ledger[4], ledger[3]
    wrong, _ = receipt([ledger[i] for i in range(6)])
    shifted = links(table, wrong)
    np.testing.assert_array_equal(decisions(wrong, current, shifted), action)
    corrupted = posterior(wrong, current, shifted, action, bits)[1]
    for tool_id in (3, 4):
        ledger[tool_id] = observations[tool_id]
    clean, _ = receipt([ledger[i] for i in range(6)])
    corrected = links(table, clean, restored=True)
    np.testing.assert_array_equal(decisions(clean, current, corrected), action)
    restored = posterior(clean, current, corrected, action, bits)[1]
    if np.max(abs(restored - after)) > 1e-8:
        raise ArithmeticError("Correction failed")
    reply = np.full((2, 3), "", dtype="U16")
    for key, val in response.items():
        reply[key] = val
    return {
        "observations": np.array(observations),
        "old": old,
        "current": current,
        "link": link,
        "action": action,
        "reply": reply,
        "before": before,
        "after": after,
        "shared": mass,
        "corrupted": corrupted,
        "restored": restored,
    }


def acquire(table):
    server = provider.Provider("test")
    if len(provider.worlds("test")) != N:
        raise ValueError("Unexpected design")
    rows = []
    for i in range(N):
        obs = server.history(i)
        rows.append(predict(table, obs, lambda j, k, i=i: server.probe(i, j, k)))
        if i % 144 == 143:
            print("recorded", i + 1, flush=True)
    return {key: np.stack([x[key] for x in rows]) for key in rows[0]}


def replay(table, v):
    for i in range(N):

        def get(j, k, i=i):
            val = v["reply"][i, j, k]
            if not val:
                raise ValueError("Probe was not performed")
            return str(val)

        row = predict(table, v["observations"][i], get)
        for key, x in row.items():
            np.testing.assert_array_equal(x, v[key][i])


FIELDS = (
    "observations",
    "old",
    "current",
    "link",
    "action",
    "reply",
    "before",
    "after",
    "shared",
    "corrupted",
    "restored",
)


def report(collect):
    source.prev.verify(data.DEST, LOCK)
    table = np.stack([read(b) for b in range(2)])
    if collect:
        if RAW.exists() or DEST.exists():
            raise FileExistsError("Use committed predictions")
        v = acquire(table)
    else:
        with np.load(RAW) as f:
            v = {k: f[k] for k in FIELDS}
    replay(table, v)
    count = (v["action"][..., 0] >= 0).sum(0)
    calls = int((v["reply"] != "").sum())
    doc = {
        "run": 5705,
        "registration": REG,
        "training": TRAIN,
        "source": LOCK,
        "models": LIVE,
        "names": NAMES,
        "seeds": live.SEEDS,
        "arms": ARMS,
        "price": PRICE,
        "environments": N,
        "outputs": 2 * N,
        "characters": CH,
        "orders": native.ORDERS,
        "calls": {"initial": 6 * N, "interventions": calls},
        "requests": count.tolist(),
        "restore": float(abs(v["restored"] - v["after"]).max()),
        "axes": {
            "observations": "environment old endpoints 0-4 then current anchor",
            "reply": "environment sentinel pair, blank if not requested",
            "link": "environment backbone seed arm sentinel/target linked index probability",
            "action": "environment backbone seed arm sentinel and pair (-1,-1 if skipped)",
            "shared": "environment backbone seed arm probability of shared change after check",
            "before": "environment backbone seed arm target output order",
            "after": "same as before",
            "corrupted": "as after with target provenance swapped",
            "restored": "as after with provenance corrected",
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
            "training",
            "source",
            "models",
            "names",
            "seeds",
            "arms",
            "price",
            "characters",
            "orders",
        ),
    )
    return check.sha(DEST)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    seal(parser.parse_args().collect)
