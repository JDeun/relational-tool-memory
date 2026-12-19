"""R5306. Compare all predictors after the same direct correction, on the same paths."""

import json

import numpy as np
import rtm_carry_online_budget_repair_routed_outcomes as prev
import torch

base = prev.prev
routed = prev.routed
risk, f, pair = prev.risk, prev.f, prev.pair
REG = "2eaab66909f570e7f2f26adcea80026576841164"
LOCK = "5aac3b1050fa600cba87705614177472aabb32d73e6aef5cb95d102815ccb955"
SEEDS = (530601, 530602)
DRAWS = 20000


def score_orders(models, k, obs, signals, one, y, stack, raw, other):
    ix, initial, current, shared, delta, _ = obs
    result = []
    for r in range(3):
        point = stack.copy()
        rel = risk.relation(signals, initial, current, r)
        computed = risk.evaluate(
            models[1, k, 1], np.column_stack((shared, rel)), one[ix], delta
        )
        if not r:
            np.testing.assert_array_equal(point[1][ix], computed)
        point[1][ix] = computed
        pred = routed.combine(
            point, np.roll(raw, -r, axis=0), np.roll(other, -r, axis=0)
        )
        gain = routed.anchor.score(y[:, None], one, pred)
        result.append(gain.mean(-1))
    return np.stack(result)


def corrected(gain, p, move, r):
    h, b = np.indices(p.shape[:2])
    total = np.zeros_like(gain[0])
    diff = np.zeros_like(total)
    for i, w in enumerate((1 - r, r / 2, r / 2)):
        destination = (i + move[..., i]) % 3
        alt = gain[destination, :, h, b].transpose(2, 0, 1)
        diff += w * (alt - gain[i]) * p[..., i]
        total += w * gain[i]
    return total + diff, diff


def bootstrap(x, draws=DRAWS):
    assert x.shape == (2, 4, 4, 2, 2, 2, 8)
    means = x.mean((1, 2))
    both = []
    for seed, v in zip(SEEDS, x, strict=True):
        w = (
            np.random.default_rng(seed)
            .multinomial(4, [0.25] * 4, (draws, 4))
            .transpose(0, 2, 1)
        )
        both.append(
            (w.reshape(draws, 16) @ v.reshape(16, -1) / 16).reshape(draws, 2, 2, 2, 8)
        )
    b = np.stack(both, axis=1)
    se = b.std(0, ddof=1)
    valid = (np.ptp(x, axis=1).max(1) > 0) & (se > 0)
    z = np.divide(abs(b - means), se, out=np.zeros_like(b), where=valid)
    c = float(np.quantile(z.reshape(draws, -1).max(1), 0.95, method="higher"))
    assert means.size == 128
    return means, se, valid, c


def summarize(blocks):
    x = np.stack(
        [[blocks[e + "/" + s + "/initial"] for s in f.SCHEDULES] for e in risk.ENVS]
    )
    assert x.shape == (2, 2, 16, 2, 2, 9)
    x = x.transpose(0, 2, 1, 3, 4, 5).reshape(2, 4, 4, 2, 2, 2, 9)
    d = x[..., :1] - x[..., 1:]
    m, se, ok, c = bootstrap(d)
    results = {}
    wins = {}
    for j, name in enumerate(routed.ARMS):
        count = 0
        for i, env in enumerate(risk.ENVS):
            for t, s in enumerate(f.SCHEDULES):
                for a, rate in enumerate(base.RATES):
                    key = f"{env}/{s}/{rate}"
                    group = {}
                    for h, method in enumerate(routed.NAMES[1:]):
                        ix = (i, t, a, j, h)
                        lo = float(m[ix] - c * se[ix]) if ok[ix] else None
                        hi = float(m[ix] + c * se[ix]) if ok[ix] else None
                        group[method] = [float(m[ix]), lo, hi]
                        count += int(lo is not None and lo > 0)
                    results.setdefault(key, {})[name] = group
        wins[name] = count
    return {
        "critical": c,
        "results": results,
        "wins": wins,
        "pass": all(v == 64 for v in wins.values()),
    }


@torch.no_grad()
def report(observer=None, source=None):
    path = f.ROOT / "rtm-autoresearch-5305-repair-routed-outcomes.json"
    srcpath = f.ROOT / "rtm-autoresearch-5292-direct-anchor.json"
    assert f.pred.sha(path) == LOCK and f.pred.sha(srcpath) == prev.LOCKS[1]
    previous = json.loads(path.read_text())
    original = json.loads(srcpath.read_text())
    assert f.pred.sha(routed.anchor.BASE) == routed.anchor.LOCK
    models = routed.anchor.restore(json.loads(routed.anchor.BASE.read_text()))
    tables, cuts = pair.calibrate(pair.prior.calibration())
    test, _, _ = pair.prior.base.prepare()
    gemma = routed.prior.gemma()
    linear = routed.linear.inputs()
    src = risk.load(False) if source is None else source
    assert src[-1] == previous["outcomes"]
    replay = {}
    blocks = {}
    err = 0.0
    for i, t, name, doc, (y, _), reads, obs in risk.panels(False, src):
        one = doc["one"][t]
        prob, _ = f.inputs(i, doc)
        values = f.duration.verify(i)
        weights = f.coefficients(i)
        stacks = [v for j, k, v in risk.predictions(models, one, reads, obs) if j == 1]
        other = [
            v[:, 1].copy()
            for v in routed.prior.proposals(
                doc, t, prob[t], values, weights, reads, gemma[0][i], 0
            )
        ]
        q = reads[:, 1, :, 0]
        signals = np.stack([q, np.zeros_like(q), linear[i, 1]], axis=2)
        gains = np.zeros((2, 2, 9, 256, 9))
        regular = np.zeros((2, 9, 256, 9))
        changes = np.zeros((2, 3, 256, 9))
        for j, g in enumerate((signals, gemma[1][i])):
            for seed, raw in enumerate(
                routed.prior.proposals(doc, t, prob[t], values, weights, reads, g, 1)
            ):
                v = score_orders(
                    models,
                    seed,
                    obs,
                    reads[:, 1, seed, 1],
                    one,
                    y,
                    stacks[seed],
                    raw,
                    other[seed],
                )
                if observer is not None:
                    observer(
                        i,
                        name,
                        j,
                        seed,
                        obs,
                        models,
                        reads,
                        one,
                        y,
                        stacks[seed],
                        raw,
                        other[seed],
                        v,
                        test,
                        tables,
                        cuts,
                    )
                regular[j] += v[0] / 5
                for e, env in enumerate(risk.ENVS):
                    key = env + "/" + name + "/initial"
                    sl = slice(128 * e, 128 * (e + 1))
                    part = slice(128 * i, 128 * (i + 1))
                    p, m = base.decisions(test[key][1], tables, cuts, seed, part)
                    for a, r in enumerate(base.RATES):
                        corrected_gain, diff = corrected(v[:, :, sl], p[1], m[1], r)
                        gains[a, j, :, sl] += corrected_gain / 5
                        if j == 0:
                            changes[a, :, sl] += diff[:3] / 5
            assert seed == 4
        np.testing.assert_array_equal(
            gains[:, 0, [1, 2, 4, 5, 6, 7]], gains[:, 1, [1, 2, 4, 5, 6, 7]]
        )
        for e, env in enumerate(risk.ENVS):
            key = env + "/" + name + "/initial"
            sl = slice(128 * e, 128 * (e + 1))
            full = doc["prob"][t, sl]
            replay.setdefault(env + "/" + name + "/all", []).append(
                (regular[:, :, sl] * full).sum(-1).mean(-1)
            )
            w = test[key][0][128 * i : 128 * (i + 1)]
            for h in range(0, 128, 32):
                ids = slice(sl.start + h, sl.start + h + 32)
                mass = w[h : h + 32]
                assert abs(mass.sum() - 16) < 1e-12
                blocks.setdefault(key, []).append(
                    (gains[:, :, :, ids] * mass).sum((-2, -1)) / 16
                )
                old = np.array(previous["blocks"][key][4 * i + h // 32]["sum"])[:, 1]
                expected = (
                    np.array([[1 - r, r / 2, r / 2] for r in base.RATES])
                    @ old
                    / (16 * 64)
                )
                err = max(
                    err,
                    float(
                        abs(
                            (changes[:, :, ids] * mass).sum((-2, -1)) / 16 - expected
                        ).max()
                    ),
                )
    for k, v in replay.items():
        err = max(err, float(abs(np.mean(v, axis=0) - original["means"][k]).max()))
    assert len(replay) == 4 and err < 1e-12, err
    return {
        "run": 5306,
        "registration": REG,
        "sources": [LOCK, prev.LOCKS[1]],
        "exploratory": True,
        "seeds": SEEDS,
        "draws": DRAWS,
        "methods": routed.NAMES,
        "arms": routed.ARMS,
        "rates": base.RATES,
        "error": err,
        "blocks": {k: np.array(v).tolist() for k, v in blocks.items()},
        **summarize(blocks),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
