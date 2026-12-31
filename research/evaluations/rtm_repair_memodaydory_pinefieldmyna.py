"""Test question substitution and abstention with identical exogenous histories."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_briskgrovejay import robust
from rtm_repair_memodaydory_oakhillsiskin import (
    a,
    acquire,
    agree,
    b,
    before,
    choose,
    cross,
    decide,
    e,
    evaluate,
    prefix,
    prior,
    rank,
    roll,
    single,
    targets,
)

SEEDS = range(350101001, 350101009)
EPS = 1.0e-12


def folded(mass, mask):
    alt = np.where(mask[None, :, None], mass[:, 1, :, ::-1], mass[:, 1])
    return mass[:, 0] + alt


def reciprocal(x):
    return 1 / (1 + np.exp(-x))


class External:
    # The public update in probability space. No cached model activations.
    def __init__(self, parts, ar, core, gamma, compact=True):
        y, n, w = parts
        self.start = np.array([w.sigmoid().item(), (-w).sigmoid().item()])
        self.weights = self.start.copy()
        self.flags = [2 * int(v[2]) - 1 for v in ar][-2:]
        self.scale, self.lag, self.fade = reciprocal(np.array(core[:3])) * [
            0.8,
            0.8,
            0.5,
        ]
        self.core = core[3:]
        self.gamma = gamma
        self.compact = compact
        self.store(
            np.stack([y[0].numpy(), n[0].numpy()])[:, None]
            * b.base.MASS[None, :, None, None, None]
        )

    def store(self, x):
        if not self.compact:
            self.x = x
            return
        self.left = x.sum(3)
        right = x.sum(1)
        self.right = right / right.sum(2, keepdims=True).clip(1.0e-100)
        assert self.left[0].size + self.right[0].size == 76

    def snapshot(self):
        x = self.left[:, :, :, None] * self.right[:, None] if self.compact else self.x
        return x, float(self.weights[0])

    def update(self, ev, mask, tab, sign):
        x, _ = self.snapshot()
        raw = x * np.stack([ev, np.where(mask[:, None], ev[:, ::-1], ev)])[None, None]
        z = raw.sum((1, 2, 3, 4))
        assert z.min() > 0
        self.weights *= z
        self.weights /= self.weights.sum()
        post = raw / z[:, None, None, None, None]
        y = (self.weights @ folded(post.sum(1), mask).reshape(2, 20)) @ tab
        now = post.sum((2, 3, 4))
        old = x.sum((2, 3, 4))
        features = np.stack(
            [np.ones_like(z), 2 * z - 1, (now**2).sum(1), abs(now - old).sum(1)], 1
        )
        rate = (self.fade * reciprocal(features @ self.core))[:, None, None, None, None]
        u = (
            post * (1 - rate)
            + post.sum(1, keepdims=True) * b.base.MASS[:, None, None, None] * rate
        )
        v = 0.9 * u + 0.05 * (u[:, :, :, b.base.GROUP[1]] + u[:, :, :, b.base.GROUP[2]])
        self.flags.append(2 * int(sign) - 1)
        hist = np.array(self.flags[::-1])
        self.flags = self.flags[-2:]
        c = (
            np.vstack(
                [
                    self.scale * b.base.SIDES[:, None] * [1, -1],
                    self.lag * np.repeat(np.r_[hist, -hist][:, None], 2, 1),
                ]
            )
            * -0.5
        )
        mag = abs(c) / 0.4
        factor = np.exp(-self.gamma * (self.weights - self.start))[:, None, None]
        f = (0.42 + c / ((1 - mag) * factor + mag))[..., None, None]
        self.store((1 - f) * v + f * v[..., ::-1])
        return y, float(self.weights[0])


def joint(snapshot, mask, menu):
    x, _ = snapshot
    prior_mass = folded(x.sum(1), mask)
    return np.stack([(prior_mass * ev).reshape(2, 20) @ tab for ev, tab in menu], 1)


def scores(pair, w):
    # pair[h,e,y] contains unnormalized response and answer masses.
    weights = np.array([w, 1 - w])
    z = pair.sum((1, 2))
    norm = weights @ z
    q = weights * z / norm
    combined = np.einsum("h,hey->ey", weights, pair) / norm
    p = combined.sum(0)
    eta = combined.sum(1)
    pe = np.divide(combined, eta[:, None], out=np.stack([p, p]), where=eta[:, None] > 0)
    delta = pe - p
    raw = 2 * (pair * delta).sum((1, 2)) - pair.sum(2) @ ((pe**2).sum(1) - p @ p)
    g = np.divide(raw, z, out=np.zeros_like(raw), where=z > 0)
    d = eta @ (delta**2).sum(1)
    worst = min(g[q > 0])
    assert abs(q @ g - d) < 1.0e-10 and worst <= d + 1.0e-10
    if min(q) > 0:
        assert (
            abs(d - worst - q[0] * max(g[0] - g[1], 0) - q[1] * max(g[1] - g[0], 0))
            < 1.0e-10
        )
    return np.array([worst, d, combined.max(1).sum()]), p, g


def question(v, force=False):
    best = max(v[:, 0])
    if not force and best <= EPS:
        return -1
    indices = np.flatnonzero(v[:, 0] >= best - EPS)
    hit = max(v[indices, 2])
    return next(int(i) for i in indices if v[i, 2] >= hit - EPS)


def external_choice(x, mask, menus):
    matrix = np.stack([scores(joint(x, mask, menu), x[1])[0] for menu in menus])
    return matrix, (question(matrix), question(matrix[:, [1, 0, 2]]))


def estimate(s, mask, regular, menus):
    table = evaluate(s, mask, regular, menus)
    table["basic"] = before(s, mask, regular)
    table["worst"], table["benefits"] = robust(s, mask, regular, menus)
    return table


def options(rec):
    w = np.array(rec["worst"])
    d = np.array([m[7] for m in rec["menus"]])
    return decide(rec, w), decide(rec, d), choose(rec, w), choose(rec, d)


class Selection:
    arms = (
        "trust",
        "expected",
        "matched",
        "force_w",
        "force_d",
        "off",
        "off_d",
        "wide",
        "wide_d",
        "direct",
        "calculator",
        "external",
        "external_d",
    )

    def __call__(self, p, ar, seq, coef, models, fits, mask, regular, menus, old, sign):
        parts = prior.split([ar], coef)
        core = models["adjust"]
        tables = {}
        for name, kind, g in (
            ("trust", "flat", fits["flat"][0]),
            ("off", "flat", 0),
            ("wide", "full", fits["full"][0]),
            ("direct", "full", 0),
        ):
            chosen = single(torch.from_numpy(p[None])) if name == "direct" else parts
            s = prefix(p, ar, seq, core, chosen, kind, g)
            tables[name] = estimate(s, mask, regular, menus)
        main = tables["trust"]
        w, d, fw, fd = options(main)
        ext = External(parts, ar, core, fits["flat"][0])
        for row, m, pack in seq:
            ext.update(row[3], m, pack[2], row[6])
        mat, (ew, ed) = external_choice(ext.snapshot(), mask, menus)
        ref = np.array(
            [[g, r[7], r[1]] for g, r in zip(main["worst"], main["menus"], strict=True)]
        )
        assert abs(mat - ref).max() < 1.0e-10 and (ew, ed) == (w, d)
        main["external"] = mat.tolist()
        off, off_d, *_ = options(tables["off"])
        wide, wide_d, *_ = options(tables["wide"])
        direct, direct_d, *_ = options(tables["direct"])
        assert direct == direct_d
        return {
            "trust": w,
            "expected": d,
            "matched": fd if w >= 0 else -1,
            "force_w": fw,
            "force_d": fd,
            "off": off,
            "off_d": off_d,
            "wide": wide,
            "wide_d": wide_d,
            "direct": direct,
            "calculator": old,
            "external": ew,
            "external_d": ed,
        }, tables

    def roll(self, *args):
        y, w, _ = roll(*args)
        return y, w, {}


def external_replay(data, core, parts, archives, gamma, y, w):
    estimates = []
    levels = []
    for i, ar in enumerate(archives):
        ext = External([p[i : i + 1] for p in parts], ar, core, gamma)
        forecasts = []
        series = []
        for t in range(20):
            p, q = ext.update(
                data[3][i, t, 0].numpy(),
                data[4][i, t].numpy(),
                data[5][i, t].numpy(),
                data[1][i, t + 4, 40].item() > 0,
            )
            forecasts.append(p)
            series.append(q)
        estimates.append(np.stack(forecasts))
        levels.append(series)
    other = torch.from_numpy(np.stack(estimates))
    diff = abs(np.array(levels) - w.numpy()).max()
    assert diff < 1.0e-10
    return [agree(other, y), float(diff)]


def study(seeds, design=None):
    if design is None:
        design = Selection()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    fits, count = e.train(first + 80000, coef, models, n)
    gamma = fits["flat"][0]
    datasets, sealed, ctx = acquire(first, coef, models, fits, n, design)
    data = datasets["trust"]

    def replay(corrected):
        archives = []
        for _, flips, ar in ctx:
            if corrected:
                ar = [
                    (q, y ^ int(bit), c)
                    for (q, y, c), bit in zip(ar, flips, strict=True)
                ]
            archives.append(ar)
        priors = prior.split(archives, coef)
        result = e.simulate(data, core, "flat", priors, gamma)
        certain = b.forward([priors[0], *data[1:]], core, "flat", 0)
        return priors, result, certain, b.fingerprint([*result[:4], certain])

    old = replay(False)
    new = replay(True)
    for tag, reference in ((False, old), (True, new)):
        repeated = replay(tag)
        assert reference[-1] == repeated[-1] and reference[1][-1] == repeated[1][-1]
        assert torch.equal(reference[1][0], repeated[1][0])
    parts = old[0]
    y, w, components, logratio, _ = old[1]
    off, w0, comp0, _, _ = e.simulate(data, core, "flat", parts, 0)
    y2, w2, comp2 = e.dense(data, core, parts, gamma)
    pp = prior.branches(data, core, "flat", parts)
    ref, rw = prior.predict(pp, 1)
    errors = [
        agree(y, y2),
        agree(components, comp2),
        (w - w2).abs().max().item(),
        agree(y[:, :1], off[:, :1]),
        agree(off, ref),
        agree(comp0, torch.cat(pp[:2])),
        (rw - w0).abs().max().item(),
    ]
    pred = {
        "memory": y,
        "feedback_off": off,
        "trust_only": old[2],
        "repair_only": new[1][0],
        "fixed": new[2],
        "transition_only": e.mix(components, w0),
        "read_only": e.mix(comp0, w),
    }
    for key, g in (("negative", -gamma), ("plus", 4), ("minus", -4)):
        pred[key] = e.simulate(data, core, "flat", parts, g)[0]
    for kind in b.KINDS:
        pred[kind + "_off"] = b.forward(data, core, kind, 0)
        if kind == "flat":
            continue
        pred[kind + "_same"] = e.simulate(data, core, kind, parts, gamma)[0]
        pred[kind + "_fit"] = e.simulate(data, core, kind, parts, fits[kind][0])[0]
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    for tag in ("adjust", "calibrated"):
        pred[tag] = a.r.forward(
            data, models[tag], torch.zeros(80, dtype=y.dtype), "memory", 1.0
        )
    errors.append(agree(pred["full_off"], pred["adjust"]))
    assert max(errors) < 1.0e-10
    for val in pred.values():
        rank(val)
    values, trusts, checks = cross(datasets, models, parts, fits, ctx, design)
    for key, name in (
        ("memory", "memory"),
        ("off", "feedback_off"),
        ("wide", "full_fit"),
        ("calculator", "legacy_calculator"),
        ("adjust", "adjust"),
    ):
        checks.append(agree(values["trust"][key], pred[name]))
    assert max(checks) < 1e-10
    errors.append(max(checks))
    for key in ("trust", "expected"):
        errors.extend(
            external_replay(
                datasets[key],
                core,
                parts,
                [ar for _, _, ar in ctx],
                gamma,
                values[key]["memory"],
                trusts[key]["memory"],
            )
        )
    gold = targets(sealed, y)
    return {
        "training": fits,
        "checks": count,
        "errors": errors,
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "gold": gold.tolist(),
        "prior": parts[2].sigmoid().tolist(),
        "trust": w.tolist(),
        "evidence": logratio.tolist(),
        "restored": [old[-1], new[-1], old[1][-1], new[1][-1]],
        "audits": [info for info, _, _ in ctx],
        "crossed": {
            k: {n: p.tolist() for n, p in v.items()} for k, v in values.items()
        },
        "trust_grid": {
            k: {n: p.tolist() for n, p in v.items()} for k, v in trusts.items()
        },
        "histories": [
            [info["t"] if info else -1, any(flips)] for info, flips, _ in ctx
        ],
        "damage": [sum(flips) for _, flips, _ in ctx],
        "fit": coef.tolist(),
        "weights": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
