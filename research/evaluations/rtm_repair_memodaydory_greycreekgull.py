"""Use intervention evidence once per pair, then project joint directional mass."""

import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_ashpointlark as a
from rtm_repair_memodaydory_ashpointlark import BACK, GRID, fresh, train, unpack
from rtm_repair_memodaydory_fieldashswift import peak
from rtm_repair_memodaydory_shoremistpipit import shared_map

SEEDS = range(244101001, 244101005)
CPU = range(244133001, 244133004)
SIZES = (256, 1024)
ARMS = ("memory", "direct", "expanded", "external", "old", "separate", "rebuild")
CONTROLS = ARMS + (
    "marginal",
    "parallel",
    "output",
    "action",
    "shared",
    "zero",
    "opposite",
)
R = np.repeat(GRID, 10)
SIG = np.tile(BACK, (5, 1))
BASIS = np.column_stack((np.ones(50), R, SIG, SIG * R[:, None]))


def shifted(seed, k):
    return int(fresh(seed - 100 * k, 66).permutation(4)[k // 2]) if k % 2 else 4


def coefficients(m, hi, lo, sign, reply):
    n = len(m)
    x = np.zeros((n, 2, 8))
    index = np.arange(n)
    x[:, 0, 0] = 1.0
    x[:, 1, 1] = m
    for j in (0, 1):
        x[index, j, sign] = x[index, j, sign] + 0.5 * reply * (hi[j] + lo[j])
        second = np.where(sign == 0, 1, sign + 3)
        x[index, j, second] = x[index, j, second] + 0.5 * reply * (hi[j] - lo[j])
    return np.stack(
        [0.55 * x[:, 0] + 0.45 * x[:, 1], 0.45 * (x[:, 0] - x[:, 1])], axis=1
    )


def dense(post, m, hi, lo, sign, reply):
    sigma = BASIS[:, sign].T

    def term(z, t):
        return 0.5 * ((z + t)[:, None] + (z - t)[:, None] * R)

    L = 1 + reply[:, None] * sigma * term(hi[0], lo[0])
    H = m[:, None] * R + reply[:, None] * sigma * term(hi[1], lo[1])
    mass = np.stack((0.55 * L + 0.45 * H, 0.45 * (L - H)), axis=1)
    assert mass.min() >= -2e-12
    return (mass[::2] * post.ravel()) @ mass[1::2].swapaxes(1, 2)


def pair(post, m, hi, lo, sign, reply, arm, check):
    if arm == "expanded":
        return dense(post, m, hi, lo, sign, reply)
    u = coefficients(m, hi, lo, sign, reply)
    G = (BASIS.T * post.ravel()) @ BASIS
    x, z = u[::2], u[1::2].swapaxes(1, 2)
    joint = x @ (G @ z) if arm == "direct" else (x @ G) @ z
    if check:
        ref = dense(post, m, hi, lo, sign, reply)
        np.testing.assert_allclose(joint, ref, atol=2e-12, rtol=0)
    assert joint.min() >= -2e-12
    return np.maximum(joint, 0.0)


def decode(proj, joint, locks, pub, expanded, check):
    total = joint.sum((1, 2))
    assert (total > 0).all()
    prob = joint / total[:, None, None]
    left = prob.sum(2)
    pi = np.clip(left[:, 0], 0, 1)
    parts = []
    for j in range(2):
        row = proj[j].copy()
        t = prob[:, j] / np.where(left[:, j, None] > 0, left[:, j, None], 1.0)
        row[1::2] = t[:, 0, None] * proj[0, 1::2] + t[:, 1, None] * proj[1, 1::2]
        parts.append(row)
    ans, kept = shared_map(*parts, pi, locks, pub, expanded)
    if check:
        np.testing.assert_array_equal(ans[locks], pub[locks])
        ref, _ = shared_map(*parts, pi, locks, pub, True)
        np.testing.assert_array_equal(ans, ref)
    return ans, kept


class Pair:
    def __init__(self, arm, check):
        self.arm = arm
        self.check = check
        self.join = arm not in ("action", "shared", "zero", "opposite", "separate")
        self.work = np.zeros(9, dtype=np.int64)

    def request(self, ask, active, choice, post, pos, neg, select, target):
        self.target = target
        self.post = post
        self.pos = pos
        self.neg = neg
        together = active[::2] & active[1::2]
        ids = 2 * np.flatnonzero(together)
        self.work[0] = len(ids)
        act = np.where(active, choice, 3)
        if self.arm == "parallel" or not len(ids):
            return act, ask(act)
        right = np.arange(len(act)) % 2 == 1
        left = ask(np.where(right, 3, act))
        # Reweight by the selected left response, never by the right response.
        mu = a.response(pos, neg, ids, act)
        evid = (
            1 + left[ids, None, None] * mu[:, :, None] * BACK[:, act[ids]].T[:, None, :]
        )
        local = post * evid
        local /= local.sum((1, 2), keepdims=True)
        m = local.sum(2) @ GRID
        g = local.sum(1) @ BACK
        cross = (GRID @ local) @ BACK
        ix = ids + 1
        values = [x.copy() for x in pos]
        values[0][ix] *= m
        for j in (1, 2):
            x = pos[j][:, ix]
            z = neg[j][:, ix]
            values[j][:, ix] = 0.5 * ((x + z) * g.T + (x - z) * cross.T)
        act[ix] = select(tuple(values))[ix]
        self.work[1] = int((act[ix] != choice[ix]).sum())
        out = left + ask(np.where(right, act, 3))
        return act, out

    def initial(self, wt, act, y):
        return wt

    def update(self, wt, w, both, need, act, y, req):
        if not self.join:
            return wt
        ids = np.flatnonzero(self.target & req)
        self.matrix = np.zeros((len(req) // 2, 2, 2))
        if not len(ids):
            return wt
        self.work[2] = len(ids) // 2
        index = np.minimum(2, act[ids]), ids
        pos, neg = self.pos, self.neg
        m = pos[0][ids].copy()
        hi = np.array([pos[j][index] for j in (1, 2)])
        lo = np.array([neg[j][index] for j in (1, 2)])
        late = np.flatnonzero(need[ids])
        sign = index[0] + 2
        if len(late):
            ii = ids[late]
            z = type(w.z)(*(field[..., ii] for field in w.z))

            def at(d):
                return a.s.a.h.channel(w._replace(z=z, d=d), both[:, :, ii], "memory")

            high, low = at(w.d[ii]), at(-w.d[ii])
            take = act[ii], np.arange(len(ii))
            m[late] = high[0]
            hi[:, late] = np.array([high[j][take] for j in (1, 2)])
            lo[:, late] = np.array([low[j][take] for j in (1, 2)])
            sign[late] = 0
        mat = pair(self.post, m, hi, lo, sign, y[ids], self.arm, self.check)
        self.matrix[ids[::2] // 2] = mat
        alt = wt.copy()
        alt[:, ids[::2]] = mat.sum(2).T
        alt[:, ids[1::2]] = mat.sum(1).T
        self.work[3] = int((np.abs(alt - wt).max(0) > 1e-12).sum())
        return alt

    def read(self, v, op, S, ix, locked, base, j):
        if not self.join or self.arm == "marginal":
            return
        mask = self.target[ix[::2]] & ~(locked[::2] & locked[1::2])
        ids = np.flatnonzero(np.repeat(mask, 2))
        if not len(ids):
            return
        vs = a.fusion.subset(v, ids)
        proj = a.h.project(vs, op, S)
        mapping = ix[ids[::2]] // 2
        ans, kept = decode(
            proj,
            self.matrix[mapping],
            locked[ids],
            a.g.public(vs),
            self.arm == "expanded",
            self.check,
        )
        if j == 1:
            change = base[ids] != ans
            self.work[4:] += [
                len(mapping),
                kept,
                len(mapping) * proj.shape[-1],
                int(change.sum()),
                int(change.reshape(-1, 2).any(1).sum()),
            ]
        base[ids] = ans

    def report(self):
        return self.work.tolist()


def episode(seed, k, n, trained, settings, policy, arm, check=False, **kwargs):
    agent = None if arm == "old" else Pair(arm, check)
    return a.episode(
        seed,
        k,
        n,
        trained,
        settings,
        policy,
        arm,
        check,
        agent=agent,
        assign=shifted,
        child=67,
        **kwargs,
    )


def batch(seed):
    fit = train(seed)
    model = unpack(fit["params"])
    data = [
        a.trial(seed + 100 * k, k, 256, model, CONTROLS, episode, shifted, 67)
        for k in range(8)
    ]
    return [data, fit["quality"], fit["params"][-1]]


def study(seeds):
    return [batch(seed) for seed in seeds]


def worker(seed, n, arm):
    before = peak()
    start = now()
    model = unpack(json.load(sys.stdin))
    prepared = now()
    rows = []
    diag = []
    for k in range(8):
        clock = []
        rows.append(episode(seed + 100 * k, k, n, *model, arm, trace=clock))
        diag.append(clock)
    end = now()
    return {
        "seed": seed,
        "n": n,
        "arm": arm,
        "before": before,
        "peak": peak(),
        "total": end - start,
        "prepare": prepared - start,
        "rows": rows,
        "diag": diag,
    }


def child(*args, data=None):
    return json.loads(
        subprocess.check_output(
            [sys.executable, __file__, *map(str, args)], input=json.dumps(data).encode()
        )
    )


def schedule():
    for j, seed in enumerate(CPU):
        for pos, n in enumerate(SIZES):
            for i in range(len(ARMS)):
                yield seed, n, ARMS[(i + 2 * j + pos) % len(ARMS)]


def measure():
    trained = {}
    out = []
    for seed, n, arm in schedule():
        if seed not in trained:
            trained[seed] = child("train", seed)
        model = trained[seed]
        r = child("worker", seed, n, arm, data=model["params"])
        r["training"] = {k: v for k, v in model.items() if k != "params"}
        out.append(r)
    verify(out)
    return out


def verify(rows):
    assert [(r["seed"], r["n"], r["arm"]) for r in rows] == list(schedule())
    for r in rows:
        assert len(r["rows"]) == len(r["diag"]) == 8
        assert r["total"] >= r["prepare"] + sum(sum(t) for _, t in r["rows"])
        assert r["peak"] >= r["before"] > 0 and r["prepare"] > 0
        t = r["training"]
        assert t["peak"] >= t["before"] > 0 and t["fit"] >= t["setup"] > 0
        assert len(t["quality"]) == 16
        for (it, parts), info in zip(r["rows"], r["diag"], strict=True):
            assert (
                len(parts) == 9
                and min(parts) > 0
                and len(info) == 16
                and sum(info[7:10]) <= parts[3]
                and info[10] <= parts[2]
            )
            assert (
                info[11] == it[1][1]
                and info[12] == 2 * r["n"]
                and info[13] == it[1][0]
                and info[14] == 2 * it[1][4] - info[11]
                and info[15] <= parts[0]
            )
            assert (
                info[1] <= info[0] <= parts[3]
                and info[2] <= parts[1]
                and min(info) >= 0
            )
            assert info[5] <= info[6] == 24 * it[1][4]
            if r["arm"] == "expanded":
                assert info[5] == info[6]
            assert len(it[0]) == 64 and len(it[1]) == 13 and it[1][-1] == 384
            assert (
                it[1][4] <= r["n"]
                and it[1][5] <= it[1][4]
                and it[1][0] + it[1][1] <= 2 * r["n"]
            )
            assert it[7][0] >= it[7][1]
            assert [sum(z[j] for z in it[6]) for j in range(4)] == [
                2 * r["n"],
                sum(it[2][:2]),
                sum(it[4][:2]),
                sum(it[5][:2]),
            ]
            assert [right - left for left, right in zip(it[2], it[3], strict=True)] == [
                plus - minus for plus, minus in zip(it[4], it[5], strict=True)
            ]
    for seed in CPU:
        for n in SIZES:
            bundle = [r for r in rows if (r["n"], r["seed"]) == (n, seed)]
            assert len(bundle) == len(ARMS)
            for i in range(8):
                result = {r["arm"]: r["rows"][i][0] for r in bundle}
                for key in ("direct", "expanded", "external", "rebuild"):
                    assert result["memory"] == result[key]
                for arm, item in result.items():
                    if arm == "old":
                        assert item[1][:8] == result["memory"][1][:8]
                    assert item[1][:6] == result["memory"][1][:6]
                    assert item[1][11:] == result["memory"][1][11:]


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        out = study(SEEDS)
    elif args[0] == "train":
        out = train(int(args[1]))
    elif args[0] == "worker":
        out = worker(int(args[1]), int(args[2]), args[3])
    elif args == ["measure"]:
        out = measure()
    elif args[0] == "verify":
        verify(json.loads(Path(args[1]).read_text()))
        out = "verified"
    else:
        raise ValueError("unknown mode")
    print(json.dumps(out, sort_keys=True, allow_nan=False))
