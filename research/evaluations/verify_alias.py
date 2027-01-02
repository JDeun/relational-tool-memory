"""Audit every observation and policy by independent ordered-pair enumeration."""

import hashlib
import itertools
import json
import lzma
from pathlib import Path

import numpy as np
from alias_lab import FINAL, NOW, OPS, PAST, PROBES, SEEDS, Lab

ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-alias-493"
TOL = 1e-10


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def validate_lab(e):
    n = e.n
    assert len(e.kind) == 256 and np.all(np.bincount(e.kind) == 64)
    assert np.array_equal((e.original != e.current).sum(-1), 2 * (e.kind % 2))
    for x in (e.original, e.current, e.roles):
        assert (np.sort(x) == np.arange(n)).all()
    assert (e.target[:, 0] != e.target[:, 1]).all()
    for i in range(len(e.kind)):
        log = np.vstack((e.old[i], e.recent[i]))
        for j, t in enumerate(e.texts[i, :6]):
            text = PAST[t] if j < 3 else NOW[t] if j < 5 else PROBES[t]
            outputs = np.array([OPS[k](text) for k in e.roles[i]])
            if j == 5:
                assert (e.codes[i] == [list(outputs).index(v) for v in outputs]).all()
                continue
            for row in log[j]:
                if j >= 3 and row.all():
                    continue
                v = np.unique(outputs[row.astype(bool)])
                assert len(v) == 1 and np.array_equal(row, outputs == v[0])
        assert len({OPS[k](FINAL[e.texts[i, 6]]) for k in e.roles[i]}) == n


def make_values(e):
    perms = np.array(list(itertools.permutations(range(e.n))))
    pairs = np.array(list(itertools.permutations(range(e.n), 2)))
    true_alias = perms.argsort(1).T[e.target].transpose(0, 2, 1)
    hits = (true_alias[:, :, None, :] == pairs).sum(-1)
    utility = (hits + (hits == 2)).astype(np.float64)
    responses = e.codes[np.arange(len(e.kind))[:, None, None], perms]
    return pairs, utility, responses


def audit_plans(e, p, reference, tables):
    pairs, utility, probing = tables
    size, n = len(e.kind), e.n
    assert p.shape == utility.shape[:2] and (p > 0).all()
    assert abs(p.sum(1) - 1).max() < 1e-12
    net = np.zeros((size, n + 1))
    optimal = np.zeros_like(net)
    expected = np.zeros_like(net)
    best = np.zeros((size, n + 1, n, 2), dtype=int)
    for j in range(-1, n):
        for answer in range(1 if j < 0 else n):
            mask = 1 if j < 0 else (probing[:, :, j] == answer)
            sub = p * mask
            scores = np.einsum("ij,ijk->ik", sub, utility)
            top = scores.max(-1)
            opt = (scores >= top[:, None] - TOL * sub.sum(1, keepdims=True)).argmax(-1)
            best[:, j + 1, answer] = pairs[opt]
            achieved = scores[np.arange(size), opt]
            net[:, j + 1] += achieved
            optimal[:, j + 1] += top
            expected[:, j + 1] += (
                reference * mask * utility[np.arange(size), :, opt]
            ).sum(-1)
    for x in (net, optimal, expected):
        x[:, 1:] -= e.fee[:, None]
    return net, optimal, expected, best


def check_execution(e, path, action, best, twin=False):
    i = np.arange(len(e.kind))
    assert np.array_equal(action, path["action"])
    active = action >= 0
    actual = e.current.copy()
    if twin:
        lookup = e.roles.argsort(1)
        ids = e.roles[i[:, None], actual]
        swapped = np.where(ids == 0, 4, np.where(ids == 4, 0, ids))
        actual = lookup[i[:, None], swapped]
    answer = np.where(active, e.codes[i, actual[i, action]], -1)
    assert np.array_equal(answer, path["answer"])
    chosen = np.asarray(path["pair"])
    assert np.array_equal(chosen, best[i, action + 1, np.maximum(answer, 0)])
    matches = actual[i[:, None], chosen] == e.target
    assert np.array_equal(
        matches, np.asarray(path["actual"]) == np.asarray(path["wanted"])
    )
    for index, map_ in enumerate(actual):
        values = [OPS[k](FINAL[e.texts[index, 6]]) for k in e.roles[index]]
        assert path["actual"][index] == [values[map_[j]] for j in chosen[index]]
        assert path["wanted"][index] == [values[j] for j in e.target[index]]
    return np.column_stack((matches, matches.all(1)))


def summary(match, action, fees, expected, mask):
    order = np.flatnonzero(mask)
    good = match[mask]
    paid = action[mask] >= 0
    cost = float(fees[mask][paid].sum())
    return {
        "first": int(good[:, 0].sum()),
        "second": int(good[:, 1].sum()),
        "both": int(good[:, 2].sum()),
        "calls": int(paid.sum()),
        "cost": round(cost, 6),
        "net": round(float(good.sum()) - cost, 6),
        "expected": float(expected[order, action[order] + 1].sum()),
    }


def action_of(data):
    return np.asarray(data["own"]["action"])


def verify_optimum(net, opt, action):
    chosen = net[np.arange(len(action)), action + 1]
    assert np.all((net.max(1) - chosen) <= TOL + 1e-12)
    assert np.all((opt.max(1) - chosen) <= 2 * TOL + 1e-12)
    early = np.arange(net.shape[1])[None, :] < action[:, None] + 1
    assert np.all(~early | (net <= net.max(1, keepdims=True) - TOL + 1e-12))


def verify_size(n, data):
    e = Lab(n, **{k: np.asarray(v) for k, v in data["lab"].items()})
    validate_lab(e)
    tables = make_values(e)
    models = data["models"]
    reference = np.array(models["target_prior"]["prob"])
    outcomes = {}
    paired = {}
    full = np.ones_like(e.kind, dtype=bool)
    for name, m in models.items():
        p = np.asarray(m["prob"])
        net, opt, expected, best = audit_plans(e, p, reference, tables)
        a = action_of(m)
        verify_optimum(net, opt, a)
        stats = {}
        for key, action in [
            ("own", a),
            ("never", np.full_like(a, -1)),
            ("fixed", np.zeros_like(a)),
            ("inside", action_of(models["inside"])),
            ("mixture", action_of(models["mixture"])),
        ]:
            ok = check_execution(e, m[key], action, best)
            stats[key] = summary(ok, action, e.fee, expected, full)
            if key == "own":
                own = ok.copy()
                stats["groups"] = [
                    summary(ok, a, e.fee, expected, e.kind == k) for k in range(4)
                ]
                stats["drop"] = [
                    summary(ok, a, e.fee, expected, e.kind != k) for k in range(4)
                ]
            if key == "never":
                stats["probe_effect"] = {
                    "gained": int((own[:, 2] & ~ok[:, 2]).sum()),
                    "lost": int((ok[:, 2] & ~own[:, 2]).sum()),
                }
        r = m["rename"]
        assert (
            max(r["posterior_max"], r["optimal_max"]) < 1e-11
            and r["utility_max"] <= 1.01e-10
        )
        stats["rename"] = r
        stats["nll"] = -float(np.log(p[np.arange(len(a)), e.truth()]).mean())
        if "audit" in m:
            audit = m["audit"]
            q = np.asarray(audit["new"])
            assert (
                digest(q) == audit["reapply_digest"]
                and digest(p) == audit["restore_digest"]
                and digest(p[1:]) == audit["untouched_digest"]
            )
            net2, opt2, _, best2 = audit_plans(e, q, reference, tables)
            a2 = np.array(audit["changed"]["action"])
            verify_optimum(net2, opt2, a2)
            edited = check_execution(e, audit["changed"], a2, best2)
            stats["audit"] = {
                "changed_probe": int((a2 != a).sum()),
                "lost_and_restored": int((own[:, 2] & ~edited[:, 2]).sum()),
                "gained_and_retracted": int((~own[:, 2] & edited[:, 2]).sum()),
                "altered_prior": int((np.abs(p - q).max(1) > 1e-9).sum()),
            }
        if n == 5:
            other = check_execution(e, m["twin"], a, best, True)
            both = own[:, 2].astype(int) + other[:, 2]
            i = np.arange(len(a))
            roles = e.roles[i[:, None], e.target]
            matters = np.isin(roles, [0, 4]).any(1)
            low, fold = e.roles.argsort(1)[:, [0, 4]].T
            informative = e.codes[i, low] != e.codes[i, fold]
            asked = (
                informative & (a >= 0) & np.isin(e.roles[i, e.current[i, a]], [0, 4])
            )
            assert np.array_equal(
                asked, np.asarray(m["twin"]["answer"]) != np.asarray(m["own"]["answer"])
            )
            assert (both[matters & ~asked] <= 1).all()
            assert np.array_equal(own[~matters & ~asked], other[~matters & ~asked])
            hit = matters & asked
            missed = matters & informative & ~asked
            impossible = matters & ~informative
            stats["twins"] = {
                "needs": int(matters.sum()),
                "possible": int((matters & informative).sum()),
                "tested": int(hit.sum()),
                "both_twins_correct": int((both[hit] == 2).sum()),
                "missed": int(missed.sum()),
                "impossible": int(impossible.sum()),
                "correct_in_impossible": int(both[impossible].sum()),
                "pair_total": int(both.sum()),
                "paired_bound": int(2 * len(a) - (matters & ~asked).sum()),
            }
        outcomes[name] = stats
        paired[name] = (own[:, 2], a, np.array(m["own"]["pair"]))
    for name, (right, act, pair) in paired.items():
        other, actual, selected = paired["inside"]
        outcomes[name]["compare_inside"] = {
            "gains": int((other & ~right).sum()),
            "losses": int((right & ~other).sum()),
            "probe_diff": int((act != actual).sum()),
            "answer_diff": int((pair != selected).any(1).sum()),
            "prob_diff": int(
                (
                    abs(
                        np.array(models[name]["prob"])
                        - np.array(models["inside"]["prob"])
                    ).max(1)
                    > 1e-9
                ).sum()
            ),
        }
    assert (
        np.max(
            np.abs(
                np.asarray(models["inside"]["prob"])
                - np.asarray(models["external"]["prob"])
            )
        )
        < 1e-11
    )
    for step in ("own", "fixed", "never", "inside", "mixture"):
        assert models["inside"][step] == models["external"][step]
    controls = set(outcomes) - {"target_prior", "inside"}
    passed = all(
        lhs[k] > rhs[k]
        for name in controls
        for lhs, rhs in zip(
            [outcomes["inside"]["own"], *outcomes["inside"]["drop"]],
            [outcomes[name]["own"], *outcomes[name]["drop"]],
            strict=True,
        )
        for k in ("first", "second", "both", "net")
    )
    return {
        "passes": passed,
        "max_copy_error": data["external_max"],
        "scores": outcomes,
    }


def verify(tag):
    packed = (ROOT / f"{tag}.json.xz").read_bytes()
    raw = json.loads(lzma.decompress(packed))
    assert raw["seed"] == SEEDS[tag]
    for row in raw["training"]["training"].values():
        assert len(row["loss"]) == 96 and np.isfinite(row["loss"]).all()
    return {
        "sha256": hashlib.sha256(packed).hexdigest(),
        "single": raw["training"]["single"],
        "mixture": raw["training"]["mixture"],
        "results": {str(n): verify_size(n, raw["runs"][str(n)]) for n in (4, 5)},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {tag: verify(tag) for tag in ("a", "b")},
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
