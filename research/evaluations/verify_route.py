"""Independent reconstruction of public payoffs, branch choices and sparse serving."""

import hashlib
import json
import lzma
from itertools import product
from pathlib import Path

import numpy as np
from route_graph import table
from route_lab import SEEDS, Delivery

ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-route-494"
PAIRS = np.array(list(product((0, 1), repeat=2)))


def digest(p):
    return hashlib.sha256(np.ascontiguousarray(p, dtype="<f8").tobytes()).hexdigest()


def exact(env, params):
    # Direct 64 by 64 transition, independent of the optimized neighbor loop.
    s = np.arange(64)
    near = np.isin(s[:, None] ^ s, 2 ** np.arange(6))
    o, r, *_ = env.public()
    weight = np.zeros((len(o), 64))
    for prob, error, switch in params:
        k = (1 - switch) * np.eye(64) + switch * near / 6
        old = np.where(o, 1 - error, error).prod(1)
        recent = np.where(r, 1 - error, error).prod(1)
        weight += prob * (old @ k) * recent
    return weight / weight.sum(-1, keepdims=True)


def verify_lab(env, answers):
    assert len(env.group) == 512 and (np.bincount(env.group) == 128).all()
    for i, (before, current, g) in enumerate(
        zip(env.earlier, env.current, env.group, strict=True)
    ):
        assert int(before ^ current).bit_count() == g % 2
        f, s = env.task_ids[i]
        assert f < 6 and f not in env.log_ids[i, 12:] and 34 <= s < 40
        assert len({f, s, *env.probe_ids[i]}) == 5
    assert np.array_equal(env.deliver(), answers)
    assert np.array_equal(table()[env.task_ids, env.current[:, None]], answers)


def choices(p, data, ref):
    _, _, targets, probes, costs = data
    hits = (targets[:, None, :, :] == PAIRS[None, :, :, None]).sum(2)
    payoff = (hits + (hits == 2)).astype(float)
    net = np.zeros((len(p), 4))
    expected = net.copy()
    selected = np.zeros((len(p), 4, 2, 2), int)
    for j in range(-1, 3):
        for y in range(1 if j < 0 else 2):
            mask = 1 if j < 0 else probes[:, j] == y
            w = p * mask
            value = (payoff * w[:, None]).sum(-1)
            top = value.max(1, keepdims=True)
            chosen = (value >= top - 1.0e-12 * w.sum(1, keepdims=True)).argmax(1)
            selected[:, j + 1, y] = PAIRS[chosen]
            net[:, j + 1] += value[np.arange(len(p)), chosen]
            expected[:, j + 1] += (payoff[np.arange(len(p)), chosen] * ref * mask).sum(
                1
            )
    net[:, 1:] -= costs
    expected[:, 1:] -= costs
    return net, expected, selected


def check_path(env, path, action, selected):
    assert np.array_equal(action, path["a"])
    y = env.probe(action)
    assert np.array_equal(y, path["y"])
    target = selected[np.arange(len(y)), action + 1, np.maximum(y, 0)]
    assert np.array_equal(target, path["pair"])
    return target


def check_model(env, what, ref):
    p = np.array(what["p"])
    assert np.all(p > 0) and np.max(abs(p.sum(1) - 1)) < 1e-12
    net, value, selected = choices(p, env.public(), ref)
    a = np.array(what["own"]["a"])
    row = np.arange(len(a))
    assert (net.max(1) - net[row, a + 1] <= 1.02e-12).all()
    assert np.all(
        (np.arange(4) >= a[:, None] + 1) | (net <= net.max(1, keepdims=True) - 0.97e-12)
    )
    seen = np.array(what["enumerated"])
    assert ((seen >= 0) & (seen <= 3)).all()
    for j in range(3):
        possible = 3 - env.fees[:, j]
        best = net[:, : j + 1].max(1)
        assert (net[:, j + 1] <= possible + 1e-12).all()
        # The count check below uses the full maximum, even for skipped alternatives.
        if j == 0:
            must = (best < possible - 1e-11).astype(int)
            could = (best <= possible + 1e-11).astype(int)
        else:
            must += best < possible - 1e-11
            could += best <= possible + 1e-11
    assert ((must <= seen) & (seen <= could)).all()
    own = check_path(env, what["own"], a, selected)
    return p, a, own, selected, value


def result(answers, pair, action, value, fees, mask, ignore=False):
    correct = answers == pair
    fee = np.where(action >= 0, fees[np.arange(len(action)), action], 0)
    both = correct.all(1)
    net = correct.sum(1) + both - fee
    expected = value[np.arange(len(action)), action + 1]
    if ignore:
        expected = value[:, 0] - fee
    return {
        "first": int(correct[mask, 0].sum()),
        "second": int(correct[mask, 1].sum()),
        "both": int(both[mask].sum()),
        "probes": int((action[mask] >= 0).sum()),
        "fee": round(float(fee[mask].sum()), 8),
        "net": round(float(net[mask].sum()), 8),
        "expected": float(expected[mask].sum()),
    }


def changes(a, b):
    return int((a != b).sum() if a.ndim == 1 else (a != b).any(axis=1).sum())


def verify_sparse(name, m, models, random):
    d = np.array(m["depth"])
    rank = np.array(m["rank"])
    sizes = m["block"]
    if name in ("single", "mixture", "target_prior"):
        assert not sizes and (d == 0).all()
    elif name in ("one", "two", "three"):
        k = ("one", "two", "three").index(name) + 1
        assert sizes == [512] * k and (d == k).all()
    else:
        if name != "external":
            assert sizes == [512, 256, 256] and sum(sizes) == d.sum()
        keep = np.argsort(-rank.reshape(-1, 64), axis=1, kind="stable")[:, :32]
        depth = np.ones((8, 64), int)
        np.put_along_axis(depth, keep, 3, axis=1)
        assert np.array_equal(d, depth.ravel())
        if name == "random":
            assert np.array_equal(rank, random)
        if name == "entropy":
            first = np.array(models["one"]["p"])
            assert np.allclose(
                rank, -(first * np.log(first)).sum(1), atol=1e-12, rtol=0
            )
        if name in ("inside", "random", "entropy", "external"):
            same = np.where(d[:, None] == 3, models["three"]["p"], models["one"]["p"])
            assert np.allclose(same, m["p"], atol=1e-12, rtol=0)
    return d


def audit(env, answers, name, m):
    q = m["audit"]
    changed = q["changed"]
    touched = np.arange(len(answers)) % 64 == 0
    altered = env.edit(touched)
    assert np.array_equal(altered.edit(touched).log_values, env.log_values)
    assert q["restored"] == q["before"] == digest(m["p"])
    assert q["reapplied"] == digest(changed["p"])
    new, a, pair, _, _ = check_model(altered, changed, np.array(changed["p"]))
    old = np.asarray(m["p"])
    pred = np.array(m["own"]["pair"])
    old_ok = (pred == answers).all(1)
    new_ok = (pair == answers).all(1)
    depth = np.array(m["depth"]) != np.array(changed["depth"])
    probe = a != m["own"]["a"]
    decision = (pair != pred).any(1)
    moved = abs(new - old).max(1) > 1e-10
    assert not (moved & ~touched & ~depth).any()
    assert ((depth & ~touched).reshape(-1, 64).sum(1) <= 1).all()
    if name in ("single", "two", "mixture"):
        assert not (decision & ~touched).any()
    return {
        key: {
            "changed_depth": int(depth[mask].sum()),
            "changed_p": int(moved[mask].sum()),
            "changed_probe": int(probe[mask].sum()),
            "changed_pair": int(decision[mask].sum()),
            "lost_restored": int((old_ok & ~new_ok & mask).sum()),
            "gained_retracted": int((new_ok & ~old_ok & mask).sum()),
        }
        for key, mask in (("edited", touched), ("other", ~touched))
    }


def verify(tag):
    packed = (ROOT / f"{tag}.json.xz").read_bytes()
    d = json.loads(lzma.decompress(packed))
    assert d["seed"] == SEEDS[tag]
    training = d["training"]
    for mode in ("inside", "late", "off"):
        assert (
            len(training[mode]["loss"]) == 128
            and len(training[mode]["gate_loss"]) == 512
        )
    env = Delivery(**{k: np.asarray(v) for k, v in d["env"].items()})
    answers = np.array(d["answers"])
    verify_lab(env, answers)
    models = d["models"]
    reference = exact(env, [[0.5, 0.03, 0.5], [0.5, 0.32, 0.5]])
    direct = ("single", "mixture", "target_prior")
    scores = {}
    worlds = {}
    ref_a = np.array(models["inside"]["own"]["a"])
    ref_pair = np.array(models["inside"]["own"]["pair"])
    ref_ok = (ref_pair == answers).all(1)
    all_rows = np.ones(len(answers), bool)
    for name, m in models.items():
        p, a, pair, selected, value = check_model(env, m, reference)
        if name in direct:
            assert np.max(abs(exact(env, training[name]) - p)) < 1e-12
        dep = verify_sparse(name, m, models, d["random"])
        stats = {"block": m["block"], "enumerated": int(sum(m["enumerated"]))}
        for key, action in (
            ("own", a),
            ("never", np.full_like(a, -1)),
            ("fixed", np.zeros_like(a)),
            ("mixture", np.array(models["mixture"]["own"]["a"])),
            ("inside", ref_a),
        ):
            chosen = check_path(env, m[key], action, selected)
            stats[key] = result(answers, chosen, action, value, env.fees, all_rows)
            if key == "never":
                stats["ignore"] = result(
                    answers, chosen, a, value, env.fees, all_rows, True
                )
                stats["pairs_changed_by_probe"] = changes(chosen, pair)
        stats["groups"] = [
            result(answers, pair, a, value, env.fees, env.group == g) for g in range(4)
        ]
        stats["drop"] = [
            result(answers, pair, a, value, env.fees, env.group != g) for g in range(4)
        ]
        stats["deep"] = [int(((env.group == g) & (dep == 3)).sum()) for g in range(4)]
        if "audit" in m:
            stats["audit"] = audit(env, answers, name, m)
        exact_pair = (pair == answers).all(1)
        stats["vs_inside"] = {
            "probe_changed": changes(ref_a, a),
            "pair_changed": changes(ref_pair, pair),
            "gain_inside": int((ref_ok & ~exact_pair).sum()),
            "loss_inside": int((~ref_ok & exact_pair).sum()),
        }
        scores[name] = stats
        cost = np.where(a >= 0, env.fees[np.arange(len(a)), a], 0)
        worlds[name] = {
            "both": exact_pair.astype(float),
            "net": (answers == pair).sum(1) + exact_pair - cost,
            "expected": value[np.arange(len(a)), a + 1],
        }
    external = models["external"]
    internal = models["inside"]
    diff = float(np.max(abs(np.array(external["p"]) - np.array(internal["p"]))))
    assert diff < 1e-12 and external["depth"] == internal["depth"]
    for k in ("own", "never", "fixed", "mixture", "inside"):
        for field in ("a", "y", "pair"):
            assert external[k][field] == internal[k][field]
    # Upper bounds select the best 32 gains per group with information
    # unavailable to the actual selector. Not an additional policy.
    routing = {}
    for key in ("both", "net", "expected"):
        low = worlds["one"][key]
        gain = worlds["three"][key] - low
        high = np.sort(gain.reshape(-1, 64), axis=1)[:, 32:].sum()
        mask = np.array(internal["depth"]) == 3
        assert abs(low.sum() + gain[mask].sum() - worlds["inside"][key].sum()) < 1e-8
        routing[key] = {
            "ceiling": float(low.sum() + high),
            "gain_positive": int((gain > 1e-9).sum()),
            "gain_negative": int((gain < -1e-9).sum()),
            "captured_positive": int((mask & (gain > 1e-9)).sum()),
            "captured_negative": int((mask & (gain < -1e-9)).sum()),
        }
    keep = [k for k in models if k not in ("inside", "target_prior")]
    passed = all(
        left[k] > right[k]
        for key in keep
        for left, right in zip(
            [scores["inside"]["own"], *scores["inside"]["drop"]],
            [scores[key]["own"], *scores[key]["drop"]],
            strict=True,
        )
        for k in ("first", "second", "both", "net")
    )
    return {
        "sha256": hashlib.sha256(packed).hexdigest(),
        "scores": scores,
        "upper": routing,
        "single": training["single"],
        "mixture": training["mixture"],
        "replica_max": diff,
        "passed": passed,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {t: verify(t) for t in ("a", "b")},
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
