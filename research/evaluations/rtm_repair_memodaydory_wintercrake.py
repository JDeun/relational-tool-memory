"""Cost and accuracy with two matched priors over the unknown flat level."""

import json

import numpy as np
import rtm_repair_memodaydory_cloudgull as test
import rtm_repair_memodaydory_copperprinia as b
import rtm_repair_memodaydory_heatherteal as h
import rtm_repair_memodaydory_poplarduck as k

f, p, d = k.f, k.p, k.d
SEEDS = range(89901001, 89901033)


def law(mode):
    r = f.RATE.copy()
    if mode in (1, 4):
        return r[:, :, ::-1]
    if mode in (2, 5):
        return np.full_like(r, 0.35 if mode == 2 else 0.65)
    if mode == 6:
        return np.broadcast_to(np.array([0.73, 0.21])[:, None, None], r.shape)
    if mode == 7:
        r[:, 2] = r[:, 2, ::-1]
    return r


def draw(rng, mode, n=256):
    v, _ = f.draw(rng, n, np.zeros(4))
    fault = (rng.random(n) < 0.38).astype(int) if mode in (3, 4) else v.fault
    return v._replace(
        fault=fault, drive=(*v.drive[:4], law(mode)[fault, v.kind], 1 - 2 * fault)
    )


def system(m, tab, flat):
    points = np.array([p.h.maps(m)[0].mean()]) if flat else k.LEVEL
    prior = np.array([0.50, 0.25, 0.25]) if flat else k.PRIOR
    P = k.basis(points)
    pairs = b.pairs(k.rates(m, points).reshape(len(points) + 2, 12))
    upper = abs(P @ tab).sum(1)
    return prior, P, pairs, upper, tab


def path(sys, bank, method):
    prior, P, q, upper, tab = sys
    w = prior
    visits = np.zeros(6, int)
    out = []
    for i in range(24 if method == "cycle" else 11):
        if method == "cycle":
            j = i % 6
        else:
            z = w[:, None, None] * q
            info = b.entropy(z.sum(0)) - w @ b.entropy(q)
            if method == "info":
                j = int(info.round(13).argmax())
            else:
                assert method == "decision"
                gain = (
                    abs((z.reshape(len(w), -1).T @ P) @ tab)
                    .sum(1)
                    .reshape(6, 4)
                    .sum(1)
                    .round(13)
                )
                j = int(np.where(gain == gain.max(), info, -1.0).argmax())
        hit = int(bank[visits[j], j])
        visits[j] += 1
        w = h.unit(w * q[:, j, hit])
        u = w @ P
        gap = w @ upper - abs(u @ tab).sum()
        assert gap >= -1e-12
        out.append((2 * i + 2, u, float(gap)))
    return out


def stop(seq):
    return next((t for t in seq[7:11] if t[2] <= 0.00015), seq[10])


def plans(systems, bank):
    options = {}
    for pre, sys in systems.items():
        for method in ("cycle", "info", "decision"):
            seq = path(sys, bank, method)
            options[pre + method + "_bound"] = stop(seq)
            options[pre + method + "_fixed"] = seq[10]
            if method == "cycle":
                options[pre + "cycle_full"] = seq[23]
    return options


def assess(rng, m, models, systems, mode, planner=plans):
    draws = (rng.random((24, 6, 2)) < law(mode).reshape(6, 2)).astype(int)
    bank = 2 * draws[:, :, 0] + draws[:, :, 1]
    opt = planner(systems, bank)
    v = draw(rng, mode)
    r = f.log(v)
    t, prob = b.e.evaluate(models, d.posterior(m, r.hist), r)
    scores = {key: b.e.average(w, t, prob) for key, (_, w, _) in opt.items()}
    truth = p.TRUTH[mode]

    def wrong(n, u):
        return int(
            n < 48 and truth >= 0 and np.argmax([u[0], u[1], sum(u[2:])]) != truth
        )

    return {
        "scores": h.grade(v, scores, "cycle_full"),
        "stats": {
            key: [n, wrong(n, u), int(n < 48), round(g, 8)]
            for key, (n, u, g) in opt.items()
        },
    }


def trial(seed, planner=plans):
    rng = np.random.default_rng(seed)
    m, _ = f.train(rng)
    models = k.anchors(m)
    tab = k.table(models, k.design(rng, m))
    systems = {"": system(m, tab, False), "fixed_": system(m, tab, True)}
    return [assess(rng, m, models, systems, i, planner) for i in range(8)]


def report(rows, seeds):
    ix = np.random.default_rng(seeds[0] + 40000).integers(
        len(seeds), size=(20000, len(seeds))
    )
    groups = {str(i): [j for j in range(8) if j != i] for i in range(8)}
    groups.update(all=range(8), known=range(6), flat=(2, 5))
    tests = {
        ref: {key: test.test(rows, ix, g, ref) for key, g in groups.items()}
        for ref in ("cycle_full", "fixed_cycle_full")
    }
    return {
        "rows": rows,
        "tests": tests,
        "summary": {key: b.e.summary(rows, key) for key in rows[0][0]["scores"]},
    }


def study(seeds=SEEDS):
    return report([trial(s) for s in seeds], seeds)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
