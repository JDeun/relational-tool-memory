"""Verify selected outcomes and score independent environments, without torch."""

import base64
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np
from rtm_change_metrics import paired_stats, path_stats

ROOT = Path("research/results/rtm-change-502")
MODES = (
    "joint",
    "mute",
    "solo",
    "reverse",
    "last",
    "greedy",
    "external",
    "mixture",
    "independent",
    "local",
    "global",
    "window",
    "all",
)
NEW = ("single", "coupled", "break")
PUBLIC = ("public1", "public2")


def random_stream(seed, stream):
    return np.random.default_rng([seed, stream])


def config(seed, public):
    if public:
        units = np.array(
            [
                [[3, 5, 9], [3, 2, 9], [3, 2, 1], [7, 2, 1], [7, 5, 1]],
                [[4, 5, 9], [5, 4, 7], [6, 3, 5], [7, 2, 3], [8, 1, 1]],
            ]
        )
        table = (units[:, np.arange(5000) // 1000] / 10).repeat(12, axis=0)
    else:
        gen = random_stream(seed, 4)

        def sample(f):
            p = [
                gen.choice(v) / 100
                for v in ((9, 12, 19, 23), (38, 42, 54, 59), (78, 81, 88, 91))
            ]
            arr = [p[j] for j in gen.permutation(3)]
            cuts = list(range(50, 300, 50)) + gen.integers(-10, 11, 5)
            segments = [arr.copy()]
            for stage in range(1, 6):
                if f == "coupled" or (f == "break" and stage < 3):
                    move = int(gen.choice([-1, 1]))
                    arr = arr[-move:] + arr[:-move]
                else:
                    j = gen.integers(3)
                    arr[j] = p[(p.index(arr[j]) + gen.integers(1, 3)) % 3]
                segments.append(arr.copy())
            return np.asarray(segments)[
                np.searchsorted(cuts, np.arange(300), side="right")
            ]

        table = np.stack([sample(f) for f in NEW for _ in range(64)])
    mu = table.transpose(1, 0, 2)
    return mu, random_stream(seed, 5 if public else 6).random(mu.shape) < mu


def unpack(code, table):
    trace = np.frombuffer(base64.b64decode(code, validate=True), dtype="u1").reshape(
        table.shape[:2]
    )
    assert trace.max() < 6
    actions = trace // 2
    rewards = trace % 2
    observed = np.take_along_axis(table, actions[:, :, None], 2)[:, :, 0]
    assert np.array_equal(observed, rewards)
    return actions, rewards


def returns(a):
    # At least 18 complete intervening trials since the last use. Ignore first visits.
    return sum(
        int(np.count_nonzero(np.diff(np.flatnonzero(a == arm)) > 18))
        for arm in range(3)
    )


def ratio(num, den):
    return float(num / den) if den else None


def aggregate(rows):
    sums = {k: sum(r[k] for r in rows) for k in rows[0]}
    n = len(rows)
    return {
        "paths": n,
        **{k: sums[k] / n for k in ("regret", "success", "optimal", "tail", "returns")},
        **{k: sums[k] for k in ("changed", "stable", "missed")},
        "delay": ratio(sums["lag"], sums["changed"]),
        "on_switch": ratio(sums["switch_loss"], sums["changed"]),
        "on_stable": ratio(sums["stable_loss"], sums["stable"]),
    }


def paired(x, seed, pooled):
    v = paired_stats(x, seed)
    if pooled:
        groups = x.reshape(3, 64)
        gen = np.random.default_rng(seed)
        m = sum(gen.choice(g, size=(4000, 64)).mean(axis=1) for g in groups) / 3
        v["low"], v["high"] = np.quantile(m, [0.025, 0.975]).tolist()
    return v


def analyze(traces, mu, coin, public, seed):
    assert set(traces) == set(MODES) and traces["external"] == traces["joint"]
    stats = {}
    for name in MODES:
        actions, rewards = unpack(traces[name], coin)
        scores = []
        for a, y, p in zip(actions.T, rewards.T, mu.transpose(1, 0, 2), strict=True):
            stat = path_stats(p, a)
            stat.update(success=int(y.sum()), returns=returns(a))
            assert 0 <= stat["regret"] <= len(a)
            assert np.isclose(
                stat["regret"], (p.max(1) - p[np.arange(len(a)), a]).sum()
            )
            scores.append(stat)
        stats[name] = scores
    out = {}
    size = 12 if public else 64
    groups = {
        name: slice(i * size, (i + 1) * size)
        for i, name in enumerate(PUBLIC if public else NEW)
    }
    if not public:
        groups["pooled"] = slice(None)
    for i, (name, index) in enumerate(groups.items()):
        section = out[name] = {}

        def arr(m, k, index=index):
            return np.array([r[k] for r in stats[m][index]])

        for mode in MODES:
            s = aggregate(stats[mode][index])
            for k in ("regret", "tail"):
                x = arr(mode, k) - arr("joint", k)
                s["advantage" if k == "regret" else "tail_advantage"] = paired(
                    x, [seed, 9, int(public), i], name == "pooled"
                )
            section[mode] = s
    return out


def predict_pair(p, target, omit):
    assert (
        p.shape == target.shape and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    )
    use = np.arange(3) != omit[:, None]
    tests = p[use].reshape(-1, 2)
    truth = target[use].reshape(-1, 2)
    success = (tests > 0.5) == (truth > 0.5)
    return np.column_stack((success, success.all(1))), ((tests - truth) ** 2).mean(1)


def gap(left, right):
    gained = (left & ~right).sum(0)
    lost = (right & ~left).sum(0)
    return {
        "gain": gained.tolist(),
        "loss": lost.tolist(),
        "net": (gained - lost).tolist(),
    }


def forced(log, mu, coin, seed):
    action, _ = unpack(log["common"], coin[:150])
    assert np.array_equal(action, random_stream(seed, 7).integers(3, size=(150, 192)))
    replies = log["responses"]
    assert set(replies) == set(MODES) | {"skip_new"}
    assert replies["external"] == replies["joint"]
    assert replies["skip_new"][0] == replies["joint"][0]
    assert replies["greedy"][1]["p"] == replies["joint"][1]["p"]
    ids = np.arange(len(action[-1]))
    actual = mu[150]

    def measure(p):
        return predict_pair(p, actual, action[-1])

    clean = replies["joint"][1]
    damaged = np.zeros_like(clean["p"])
    assert len(log["repair"]) == 2
    for parity, (bad, fixed, undo, redo) in enumerate(log["repair"]):
        assert bad == undo and fixed == redo == clean
        changed = ids % 2 == parity
        for key in ("p", "a"):
            x = np.asarray(bad[key])
            assert np.array_equal(x[~changed], np.asarray(clean[key])[~changed])
        damaged[changed] = np.asarray(bad["p"])[changed]
    truth = measure(np.asarray(clean["p"]))[0]
    alternatives = {k: np.array(v[1]["p"]) for k, v in replies.items()}
    alternatives["damaged"] = damaged
    alternatives["prior"] = np.array(replies["joint"][0]["p"])
    out = {}
    for k, p in alternatives.items():
        hit, mse = measure(p)
        delta = gap(truth, hit)
        out[k] = {
            "hits": hit.sum(0).tolist(),
            "delta": delta,
            "mse": float(mse.mean()),
            "by_family": hit.reshape(3, 64, 3).sum(1).tolist(),
            "flips": int(
                np.any((np.asarray(clean["p"]) > 0.5) != (p > 0.5), axis=1).sum()
            ),
        }
        if k in replies:
            a = np.asarray(replies[k][1]["a"])
            assert a.shape == (192,) and np.isin(a, [0, 1, 2]).all()
            out[k]["next_loss"] = float((actual.max(1) - actual[ids, a]).mean())
    return out


def decide(unseen, diag):
    pooled = unseen["pooled"]
    strict = all(
        pooled[k]["advantage"]["worst"] > 1e-12
        and pooled[k]["advantage"]["mean"] > 1e-12
        for k in MODES
        if k not in ("joint", "external")
    )
    family_ok = all(
        unseen[f][k]["advantage"]["mean"] >= -1e-12
        for f in NEW
        for k in ("mixture", "solo")
    )
    pairs_ok = all(
        min(diag[k]["delta"]["net"]) > 0 for k in ("mixture", "mute", "solo")
    )
    gain = unseen["coupled"]["mute"]["advantage"]["mean"] > 0
    smaller = (
        unseen["coupled"]["mute"]["tail_advantage"]["mean"]
        > unseen["break"]["mute"]["tail_advantage"]["mean"]
    )
    return {
        "strict": strict,
        "no_family_loss": family_ok,
        "common": pairs_ok,
        "pass": strict and family_ok and pairs_ok,
        "coupled_gain": gain,
        "less_after_break": smaller,
    }


def evaluate(rep):
    path = ROOT / ("first.json.xz", "second.json.xz")[rep]
    blob = path.read_bytes()
    data = json.loads(lzma.decompress(blob))
    seed = 502101001 + 1000 * rep
    assert data["seed"] == seed
    fit = data["fit"]
    trace = np.asarray(fit["trace"])
    assert trace.shape == (224, 2) and np.isfinite(trace).all() and np.all(trace > 0)
    for record in fit["weights"]:
        sizes = {
            k: len(base64.b64decode(v, validate=True)) // 4 for k, v in record.items()
        }
        assert sizes == {
            "write.weight": 24 * 26,
            "write.bias": 24,
            "read.weight": 12,
            "read.bias": 1,
        }
    assert len(fit["weights"]) == 2
    report = {
        "sha256": hashlib.sha256(blob).hexdigest(),
        "seed": seed,
        "training": fit["digest"],
        "versions": data["versions"],
        "first": trace[:16].mean(0).tolist(),
        "last": trace[-16:].mean(0).tolist(),
    }
    for public in (True, False):
        name = "public" if public else "unseen"
        mu, coin = config(seed, public)
        report.update(analyze(data[name], mu, coin, public, seed))
        if not public:
            report["diagnostic"] = forced(data["forced"], mu, coin, seed)
    report["decision"] = decide(report, report["diagnostic"])
    report["restored"] = True
    return report


if __name__ == "__main__":
    results = [evaluate(i) for i in range(2)]
    assert results[0]["training"] != results[1]["training"]
    print(json.dumps(results, indent=2, sort_keys=True, allow_nan=False))
