"""R1228. Recompute the unshifted posterior at the first new inspection."""

import numpy as np
import rtm_trust_coupled as limit
import rtm_trust_utility_score as past
import torch

trial, b, root, plan, digest = past.trial, past.b, past.root, past.plan, past.digest
surf = trial.surf
DIRECT = "caf207e1fa91dae150b1a303cc3f6b0016d7068edcdbb366bc0ccf79c58aee91"
PATH = root / "rtm-autoresearch-1228-restarts.json.gz"
RULES = ("restart", "earlier")


def first(steps):
    return next((t for t in steps if t >= 32), 64)


def project(joint):
    p = joint[:, :, 1].sum(1)
    c, f = joint[:, 1:3].sum(2).T
    assert (c + f > 0).all()
    return p, c / (c + f)


def build(args, h, price, row, nodes):
    ref = row["active"]
    steps = ref["steps"]
    head = [t for t in steps if t < 32]
    archive = dict(zip(row["all"]["steps"], row["all"]["replies"], strict=True))
    tables = {}

    for t in sorted({first(n["steps"]) for n in nodes}):
        prefix = head + ([t] if t < 64 else [])
        calls = []

        def read(i, log=calls):
            assert not log or log[-1] < i
            log.append(i)
            return archive[i]

        used, joint, _ = plan.policy.trace(
            *args,
            h,
            set(prefix),
            read,
            "active",
            price,
            fixed_before=t + 1 if t < 64 else 64,
        )
        assert (
            calls == list(used) and len(calls) == 8 and calls[: len(prefix)] == prefix
        )
        assert first(calls) == t
        q, w = project(joint[32:])
        np.testing.assert_allclose(
            joint[: min(first(steps), t)],
            ref["joint"][: min(first(steps), t)],
            rtol=0,
            atol=1e-10,
        )
        if t == first(steps):
            assert calls == steps and list(used.values()) == ref["replies"]
            np.testing.assert_allclose(joint, ref["joint"], rtol=0, atol=1e-10)
        tables[str(t)] = {
            "steps": calls,
            "replies": list(used.values()),
            "p": q.tolist(),
            "r": w.tolist(),
        }
    return tables


def curves(nodes, tables, rule, original):
    assert rule in RULES
    result = []
    for node in nodes:
        t = first(node["steps"])
        if rule == "earlier":
            t = min(t, first(original))
        choice = tables[str(t)]
        p = np.asarray(choice["p"])[t - 32 :]
        suffix = np.stack([1 - p, p], 1)
        curve = np.asarray(node["curve"]).copy()
        curve[t - 32 :] = suffix[:, None, :] * 0.5
        result.append(
            {
                "steps": choice["steps"],
                "ranges": node["ranges"],
                "curve": curve.tolist(),
            }
        )
    surf.audit(result)
    return result


def simulate(tables, ref, old, s, nodes, rule):
    event = first(old["D"]["steps"])
    regular = first(ref["steps"])
    t = event if rule == "restart" else min(event, regular)
    selected = tables[str(t)]
    neutral = tables[str(regular)]

    def merge(new, source, cut):
        return new | {k: source[k][: cut - 32] + new[k][cut - 32 :] for k in ("p", "r")}

    result = {
        "B": selected,
        "C": merge(neutral, old["C"], regular),
        "D": merge(selected, old["D"], t),
    }
    matches = [n for n in nodes if any(a <= 16 * s <= c for a, c in n["ranges"])]
    assert len(matches) == 1 and matches[0]["steps"] == selected["steps"]
    np.testing.assert_allclose(
        surf.predict(matches[0]["curve"], 16 * s), result["D"]["p"], rtol=0, atol=1e-10
    )
    if s == 0:
        for arm in result.values():
            for key in ("p", "r"):
                np.testing.assert_allclose(arm[key], neutral[key], rtol=0, atol=1e-10)
    return result


def replay(model, key, source, tables, raw):
    doc = past.link(model, key)
    name = model or "utility_bilinear"
    slot = trial.prev.data.ORDER.index(("active", 32))
    s = doc["signals"][name][:, slot]
    signals = {name + "_" + k: s[:, None] for k in RULES}
    paths = []
    for i, row in enumerate(source["paths"]):
        old = doc["paths"]["active_32"][i][name]
        out = {}
        for rule in RULES:
            nodes = curves(
                raw["paths"][i]["nodes"], tables[i], rule, row["active"]["steps"]
            )
            out[name + "_" + rule] = simulate(
                tables[i], row["active"], old, s[i], nodes, rule
            )
        paths.append(out)
    trial.prev.verify(paths, signals, 0, "active", 32, source)
    return {
        "model": model,
        "paths": {"active_32": paths},
        "signals": {k: v.ravel().tolist() for k, v in signals.items()},
    }


def inputs():
    source = b.fresh.read(plan.PATH)
    raw = b.fresh.read(surf.PATH)
    assert (
        digest(raw) == limit.past.LOCK
        and digest(source) == raw["source"] == trial.test.prev.LOCK
    )
    return source, raw


def prepare():
    source, raw = inputs()
    prices = b.fresh.read(plan.price.PATH)
    assert digest(prices) == plan.PRICES
    price = {"active": np.asarray(prices["prices"]["active"])}
    entries, key = plan.more.trial.load()
    assert key == plan.more.SOURCE
    rates, trained = plan.price.base.learn()
    assert trained == prices["training"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    tables = [None] * 128
    for i, v in enumerate(plan.more.trial.versions):
        block, lane = divmod(i, 8)
        side, family = divmod(lane, 4)
        with plan.more.trial.rep.active(v):
            for j, (_, args, _) in enumerate(
                plan.price.paths(weights, entries[str(v)], family, 1)
            ):
                idx = ((block * 4 + family) * 8 + j) * 2 + side
                tables[idx] = build(
                    args,
                    rates[3],
                    price,
                    source["paths"][idx],
                    raw["paths"][idx]["nodes"],
                )
        print(v, flush=True)
    direct = replay(None, DIRECT, source, tables, raw)
    return {
        "run": 1228,
        "source": limit.past.LOCK,
        "direct": DIRECT,
        "tables": tables,
        "predictions": direct,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(sum(map(len, doc["tables"])), digest(doc))
