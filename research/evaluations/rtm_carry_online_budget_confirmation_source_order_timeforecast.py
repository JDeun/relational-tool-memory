"""R5723. Forecast a new switching process from three confirmed events."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_temporal as data
import rtm_carry_online_budget_confirmation_source_order_temporal_controls as controls
import rtm_carry_online_budget_confirmation_source_order_temporal_live as live

paired = data.paired
source, check = data.source, data.check
REG = data.REG
TRAIN = "679347c5dbdb808ae8027c5651df264f7445b79e"
LOCK = "2ce41af9828c01a3c2d91e11c97425192532d2f146cd60035aa0ac44c5ebc5a7"
MODELS = (
    "a55c65c9d6b79fb667c3b2c81d01b6e13ed878bf7ffef38e23776eca9d8cc6d7",
    "59776ff8adfe8712b1f5bb283d993bd751732d87dfac43aab892b0a810f8cb07",
)
DEST = check.ROOT / "rtm-autoresearch-5723-confirmation-source-order_timeforecast.json"
RAW = DEST.with_suffix(".npz")
N = 2048
RATES = (0.0, 0.125, 0.35)
SEED = 572300
CH = ("1", "4", "7")
ARMS = (*live.ARMS, "pattern", "count", "whole", "trainFilter", "informed")
KEYS = (
    "run",
    "registration",
    "training",
    "source",
    "models",
    "arms",
    "names",
    "seeds",
    "rates",
    "characters",
    "simulation",
    "price",
)


def parameters(b):
    name = paired.transfer.frozen.NAMES[b]
    path = (
        check.ROOT
        / f"rtm-autoresearch-{5721 + b}-confirmation-source-order_temporal_live-{name}.json"
    )
    source.prev.verify(path, MODELS[b])
    doc = json.loads(path.read_text())
    v = doc["live"]
    if (
        v["ordinary"] != [6, 0]
        or v["backbone"] != name
        or v["revision"] != paired.transfer.frozen.REVISIONS[b]
    ):
        raise ValueError("Failed model audit")
    if any(
        max(v[k].values()) >= 1e-7
        for k in ("fullNormalized", "cacheNormalized", "offNormalized")
    ):
        raise ArithmeticError("Block mismatch")
    if any(
        g["relative"] >= 1e-5 or min(g["norm"]) <= 0 for g in v["gradient"].values()
    ):
        raise ArithmeticError("Gradient mismatch")
    with np.load(path.with_suffix(".npz")) as f:
        for k, val in {
            "arms": live.ARMS,
            "methods": live.METHODS,
            "steps": 96,
            "seeds": live.SEEDS,
            "source": live.LOCK,
            "registration": REG,
            "run": 5721 + b,
            "name": name,
        }.items():
            np.testing.assert_array_equal(f[k], val)
            np.testing.assert_array_equal(doc[k], val)
        np.testing.assert_array_equal(f["catalog"], data.CATALOG)
        np.testing.assert_array_equal(f["donor"], live.DONOR)
        h, z, score = f["features"], f["writes"], f["logits"]
        for j, m in enumerate((0, 1, 2, 3, 4, 0, 0, 0, 0)):
            val = data.CATALOG[live.DONOR] if j == 7 else data.CATALOG
            x = np.concatenate((2 * val[:, ::-1] - 1, np.ones((64, 2, 1))), -1)
            expected = 0.15 * np.tanh(
                np.einsum("tji,sjih->sthj", x, f["encoder"][:, m])
            )
            if j == 6:
                expected[..., 1] = 0
            np.testing.assert_allclose(z[:, j], expected, atol=1e-12, rtol=0)
            features = np.concatenate(
                (z[:, j].reshape(3, 64, 16) / 0.1, h[:, j]), axis=-1
            )
            y = (
                np.einsum("std,sd->st", features, f["weight"][:, m])
                + f["bias"][:, m, None]
            )
            np.testing.assert_allclose(y, score[:, j], atol=1e-10, rtol=0)
        return score


def readers():
    source.prev.verify(data.DEST, LOCK)
    with np.load(data.RAW) as f:
        rates = controls.frequency(data.CATALOG, f["counts"], f["hits"]).T
    constant = np.vstack((rates, controls.filtering(data.CATALOG, 0.125)))
    scores = np.stack([parameters(i) for i in range(2)])
    return np.concatenate(
        (np.clip(np.tanh(scores / 2), 0, 1), np.broadcast_to(constant, (2, 3, 4, 64))),
        axis=2,
    )


def lookup(records, table):
    if (
        records.ndim != 2
        or records.shape[1] != 3
        or not np.isin(records, [0, 1, 2, 3]).all()
    ):
        raise ValueError("Three confirmation pairs required")
    bits = np.stack((records // 2, records % 2), 1)
    idx = bits.reshape(-1, 6) @ np.array([32, 16, 8, 4, 2, 1])
    np.testing.assert_array_equal(bits, data.CATALOG[idx])
    return idx, np.moveaxis(table[..., idx], -1, 0)


def report(collect=False):
    table = readers()
    rate = np.repeat(RATES, N)
    n = len(rate)
    if collect:
        if DEST.exists() or RAW.exists():
            raise FileExistsError("Replay only")
        w, _ = data.draw(
            np.random.Generator(np.random.PCG64(SEED)), rate, training=False
        )
        server = data.Server(w, CH)
        obs = np.asarray([server.history(i) for i in range(n * 11)]).reshape(n, 11, 6)
        reply = np.full((n, 11), "", dtype="U16")
    else:
        with np.load(RAW) as f:
            obs, past, reply = [f[k] for k in ("observations", "past", "replies")]
    c = paired.decode(obs, CH[0])
    active, peer, pair, hist = paired.prepare(c)

    def fetch(start, mask):
        sl = slice(start, start + mask.shape[1])
        if collect:
            for i, j in np.argwhere(mask):
                j += start
                reply[i, j] = server.probe(
                    int(i * 11 + j), int(peer[i, j]), int(pair[i, j])
                )
        sub = reply[:, sl]
        if not np.array_equal(mask, sub != ""):
            raise ValueError("Wrong response coverage")
        options = np.asarray(data.base.options(CH[1]))[pair[:, sl]]
        if not (sub[mask, None] == options[mask]).any(-1).all():
            raise ValueError("Unknown response")
        bit = np.take_along_axis(
            paired.transfer.CODES[c[:, sl, 5]], pair[:, sl, None], axis=-1
        )[..., 0]
        return mask & ((sub == options[..., 1]) == bit)

    prev = fetch(0, active[:, :3])
    if collect:
        past = np.array(
            [[server.targets(i * 11 + j) for j in range(3)] for i in range(n)]
        )
    records = paired.completed(c[:, :3], paired.decode(past, CH[2]), prev)
    idx, estimate = lookup(records, table)
    informed = np.concatenate(
        [
            controls.filtering(data.CATALOG, r)[ix]
            for r, ix in zip(RATES, np.split(idx, 3), strict=True)
        ]
    )
    means = np.concatenate(
        (estimate, np.broadcast_to(informed[:, None, None, None], (n, 2, 3, 1))), -1
    )
    live_anchor = active[:, 3:]
    ask = paired.decisions(live_anchor, means)
    yes = fetch(3, ask.any((2, 3, 4)))
    post = paired.forecast(hist[:, 3:], yes, live_anchor, means, ask)
    np.testing.assert_array_equal(ask[..., 0], ask[..., 8])
    error = abs(post[..., 0, :] - post[..., 8, :]).max()
    if error > 1e-8:
        raise ArithmeticError("Restoration")
    doc = {
        "run": 5723,
        "registration": REG,
        "training": TRAIN,
        "source": LOCK,
        "models": MODELS,
        "arms": ARMS,
        "names": paired.transfer.frozen.NAMES,
        "seeds": live.SEEDS,
        "rates": RATES,
        "characters": CH,
        "simulation": SEED,
        "price": paired.bound.shifted.PRICE,
        "histories": n,
        "pastConfirmations": n * 3,
        "forecasts": n * 8,
        "targetsOpened": 0,
        "checks": ask.sum((0, 1)).tolist(),
        "union": int((reply[:, 3:] != "").sum()),
        "restoration": float(error),
        "axes": {
            "observations/classes": "group event 5 historical + current anchor",
            "past": "group first 3 events two target strings",
            "replies": "group event, blank when no method needed a query",
            "records": "group completed event 2*S+T",
            "index": "group catalog row",
            "table": "backbone seed arm except informed, pattern",
            "means": "group backbone seed arm",
            "ask": "group future event backbone seed arm",
            "post": "as ask then probability on new anchor order for each target",
        },
    }
    return doc, {
        "observations": obs,
        "classes": c,
        "past": past,
        "replies": reply,
        "records": records,
        "index": idx,
        "table": table,
        "means": means,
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
