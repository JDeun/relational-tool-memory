"""Recompute the registered metrics from the four frozen prediction files.

Uses only NumPy and the local state contract. No need for model weights to audit.
"""

import hashlib
import json
import lzma
from dataclasses import asdict
from pathlib import Path

import numpy as np
import rtm_retail as task

ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-retail-487"
BASIC = {
    "base",
    "inside",
    "reverse",
    "point",
    "after",
    "logits",
    "kernel",
    "single",
    "nearest",
}
EXTRA = {"stale", "stale_base", "policy", "external"}
SEALED = {
    "06-0": "6648f59456651648c7995e45887f6d08f3ba6e769ffcf25fc25fff52cc621729",
    "06-1": "451fd02c274a61030c20254959a8e7ffde6e3e6ee8129c6c092fba9c308cc229",
    "17-0": "38d77d6719134530be65c5c7cf775b31f2bc43c13557a0fd29cc2cfb5271b8d0",
    "17-1": "5fa90b966808f53ac03127083545c5eb4e442053ced3813ab52a4952320aded3",
}
WEIGHTS = {
    "06": "7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa",
    "17": "3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6",
}


def policy(req, changed, reply):
    if changed and req.operation in {"ship", "cancel"}:
        return 4
    return task.ACTIONS.index(req.operation) if reply in (0, 1) else 3


def arrays(data, n, keys):
    assert set(data) == keys
    a = {k: np.array(s, dtype=np.float64) for k, s in data.items()}
    assert all(s.shape == (n, 5) and np.isfinite(s).all() for s in a.values())
    return a


def scores(train, record, out, n, keys):
    a = arrays(out, n, keys)
    k, d = (np.array(train[key]) for key in ("current", "delta"))
    x, z = (np.array(record[key]) for key in ("current", "delta"))
    assert x.shape == z.shape == (n, 48)
    for matrix in (k, d):
        assert matrix.shape == (48, 48)
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-11)
        np.testing.assert_allclose(np.diag(matrix), 1, atol=1e-11)
        assert np.linalg.eigvalsh(matrix).min() > -1e-9
    y = np.eye(5)[train["labels"]]
    for name, data, cross in (("kernel", k * (1 + d), x * (1 + z)), ("single", k, x)):
        # Solve by the test similarities instead of the training labels.
        val = np.linalg.solve(data + np.eye(48) / 10, cross.T).T @ y
        np.testing.assert_allclose(
            a[name], 6 * (val - val.mean(1)[:, None]), atol=1e-10, rtol=1e-10
        )
    np.testing.assert_allclose(a["logits"], a["base"] + a["kernel"], atol=1e-10)
    np.testing.assert_array_equal(a["nearest"], y[x.argmax(1)])
    for key in ("write_norm", "mlp_delta"):
        v = np.array(record[key])
        assert v.shape == (n,) and np.isfinite(v).all() and min(v) > 0
    return {k: v.argmax(1) for k, v in a.items()}


def count_joint(mask, size):
    return int(np.all(mask.reshape(-1, size), axis=1).sum())


def assess(pred, items, gold):
    valid, wrong, accepted, held, db = [], 0, 0, 0, 0
    for choice, item, truth in zip(pred, items, gold, strict=True):
        r, changed, reply, _, session, _ = item
        assert session.reads == 1
        op, expected = task.targets(r, changed, reply < 2)
        assert op == truth
        state, ok = session.execute(int(choice))
        assert session.state == task.create(r, changed)
        assert session.state["orders"][r.past] == state["orders"][r.past]
        if choice != truth and choice < 3:
            wrong += 1
            accepted += int(ok and state != session.state)
        held += int(choice >= 3 and truth < 3)
        db += int(state == expected)
        valid.append(choice == truth and ok and state == expected)
    mask = np.array(valid)
    # Moving from pending to modified changes the target for ship and cancel.
    divergent = gold.reshape(-1, 4)[:, 0] != gold.reshape(-1, 4)[:, 2]
    assert int(divergent.sum()) == 8
    return {
        "both": count_joint(mask, 2),
        "pairs": count_joint(mask, 4),
        "changed_target_pairs": count_joint(mask.reshape(-1, 4)[divergent], 4),
        "en": int(mask[::2].sum()),
        "ko": int(mask[1::2].sum()),
        "by_action": [int(mask[gold == i].sum()) for i in range(5)],
        "wrong": wrong,
        "applied": accepted,
        "held": held,
        "db": db,
    }


def verify(tag, rep):
    path = ROOT / f"qwen-{tag}-{rep}.json.xz"
    packed = path.read_bytes()
    assert hashlib.sha256(packed).hexdigest() == SEALED[f"{tag}-{rep}"]
    d = json.loads(lzma.decompress(packed))
    assert d["tag"] == tag and d["rep"] == rep and d["weights"] == WEIGHTS[tag]
    seeds = task.SEEDS[rep]
    assert d["seeds"] == list(seeds)
    train, test = [task.scenes(seed, 2 * rep + j) for j, seed in enumerate(seeds)]
    assert len(train) == len(test) == 48
    assert {s for r, *_ in train for s in (r.order, r.past)}.isdisjoint(
        {s for r, *_ in test for s in (r.order, r.past)}
    )
    pairs = [r[-1] for r in train + test]
    general = task.general()
    texts = list(dict.fromkeys([s for v in pairs for s in v] + [s for s, _ in general]))
    assert len(texts) == len(d["lengths"]) == 112
    assert (
        d["input_hash"]
        == hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
    )
    assert d["lookup"] == [[texts.index(p) for p in v] for v in pairs]
    assert d["request"] == [asdict(v[0]) for v in test] and d["seen"] == pairs[48:]
    assert d["pre"] != d["post"]
    for i in range(48, 96, 4):
        for j in (i, i + 1):
            assert pairs[j][0] == pairs[j][1] == pairs[j + 2][0] != pairs[j + 2][1]
    assert d["training"]["labels"] == [policy(*q[:3]) for q in train]
    gold = np.array([policy(*q[:3]) for q in test])
    assert np.bincount(gold).tolist() == [4, 8, 4, 16, 16]
    data = d["predictions"]
    pred = scores(d["training"], d["record"], data, 48, BASIC | EXTRA)
    assert pred["policy"].tolist() == [task.parse_public(q[-1][1]) for q in test]
    np.testing.assert_array_equal(pred["policy"], gold)
    for key in ("stale", "stale_base"):
        view = np.array(data[key]).reshape(12, 2, 2, 5)
        np.testing.assert_array_equal(view[:, 0], view[:, 1])
    diff = np.max(np.abs(np.array(data["inside"]) - data["external"]))
    assert diff < 0.001 and np.array_equal(pred["external"], pred["inside"])
    results = {k: assess(v, test, gold) for k, v in pred.items()}
    # Eight of the twelve indistinguishable pairs require a different action.
    for key in ("stale", "stale_base"):
        assert results[key]["pairs"] <= 4 and results[key]["both"] <= 16
        assert results[key]["changed_target_pairs"] == 0
    assert results["inside"] == results["external"]
    math = scores(d["training"], d["general_record"], d["general"], 16, BASIC)
    truth = np.array([y for _, y in general])
    base = math["base"] == truth
    controls = {
        k: {
            "correct": int(sum(v == truth)),
            "lost": int(sum(base & (v != truth))),
            "changed": int(sum(v != math["base"])),
        }
        for k, v in math.items()
    }
    changes = {}
    current = (pred["inside"] == gold).reshape(-1, 2).all(1)
    for k, v in pred.items():
        ref = (v == gold).reshape(-1, 2).all(1)
        changes[k] = [
            int(sum(current & ~ref)),
            int(sum(~current & ref)),
            int(sum(v != pred["inside"])),
        ]
    return {
        "sha256": hashlib.sha256(packed).hexdigest(),
        "input": d["input_hash"],
        "max_error": float(diff),
        "orders": results,
        "confusion": {
            k: np.bincount(5 * gold + v, minlength=25).reshape(5, 5).tolist()
            for k, v in pred.items()
        },
        "mlp_changed": int((np.array(d["record"]["mlp_delta"]) > 0).sum()),
        "arithmetic": controls,
        "wins_losses_different": changes,
    }


def report():
    result = {
        tag + "-" + str(rep): verify(tag, rep) for tag in ("06", "17") for rep in (0, 1)
    }
    inputs = [r["input"] for r in result.values()]
    assert inputs[:2] == inputs[2:] and inputs[0] != inputs[1]
    assert len({r["sha256"] for r in result.values()}) == 4
    return result


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
