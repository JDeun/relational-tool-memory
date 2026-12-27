"""FORKTAIL. Randomize control polarity before measurement, then decode locally."""

import json

import rtm_repair_memodaydory_manakin as z
import torch
from rtm_repair_memodaydory_manakin import D, g, h, m, q, s

SEEDS = range(30101001, 30101009)
LAW = g.BASE._replace(c=(14 / 49, 11 / 49, 24 / 49), rho=0.5)
FAULTS = ("clean", "offset", "flip", "drop", "raw", "decoded")
PLANS = ("fixed", "together", "random", "separate")


def instrument(c, seed, fault, rho):
    rng = torch.Generator().manual_seed(seed)
    size = len(c)

    def uniform(cols=1):
        return torch.rand(size, cols, generator=rng, dtype=D)

    random = m.sign(uniform(2))
    u = m.sign(uniform(2))
    gain = torch.ones_like(u)
    bad = uniform(2) < 0.25
    if fault == "flip":
        gain[bad] = -1.0
    elif fault == "drop":
        gain[bad] = 0.0
    coin = uniform(2)
    duplicate = uniform().flatten() < 7 / 8

    def measure(mode):
        separate = mode == "separate"
        signs = (
            random if mode in ("random", "separate") else random[:, :1].expand(-1, 2)
        )
        if mode == "fixed":
            signs = torch.ones_like(random)
        b = (u if separate else u[:, :1]) / 4 + torch.tensor([0.125, -0.125], dtype=D)
        slope = gain if separate else gain[:, :1]
        mu = signs * slope * rho * c[:, None]
        if fault != "clean":
            mu = mu + b
        assert float(mu.abs().max()) <= 1.0
        raw = m.sign(coin, mu)
        if not separate and fault == "raw":
            raw[duplicate, 1] = raw[duplicate, 0]
        decoded = raw * signs
        if not separate and fault == "decoded":
            decoded[duplicate, 1] = decoded[duplicate, 0]
        return decoded

    return measure


def calibrated(checks):
    base = g.BASE._replace(rho=0.5)
    delta = checks.mean() / base.rho
    active = checks.prod(1).mean() / base.rho**2
    prior = torch.stack(
        ((active + delta) / 2, (active - delta) / 2, 1 - active)
    ).clamp_min(0.01)
    return base._replace(c=tuple((prior / prior.sum()).tolist())), float(active)


def fit(d, checks, labels):
    law, active = calibrated(checks)
    mats = g.moments(d.x, d.o, checks.mean(1), law)
    S, H = z.signals(d.x, checks.T, law.rho)
    scores = z.matrices(mats, law, S, H)
    nets = {}
    for k in ("spectral", "covariance"):
        u = torch.linalg.eigh(scores[k])[1][:, -1]
        nets[k] = g.lift(u if labels @ u >= 0 else -u, mats)
    nets["plain_first"] = g.lift(labels, mats)
    return nets, law, active


def task(seed, fault):
    axes = torch.linalg.qr(
        torch.randn(8, 3, generator=torch.Generator().manual_seed(seed), dtype=D)
    )[0].T.contiguous()
    axes[2] = axes[1].clone()
    support, _, truth = h.trial(seed + 1000, 4096, axes, LAW)
    observe = instrument(truth.c, seed + 2000, fault, LAW.rho)
    anchors = q.plain(seed + 3000, 8, axes[0])
    labels = (s.combine(anchors.x, anchors.mean) * (2 * anchors.y - 1)[..., None]).mean(
        (0, 1)
    )
    plain = q.plain(seed + 4000, 1024, axes[0])
    test, _, t = h.trial(seed + 5000, 1024, axes, LAW)
    values = {"general": {}, "tool": {}}
    meta = {}
    max_error = 0.0
    for mode in PLANS:
        nets, law, active = fit(support, observe(mode), labels)
        meta[mode] = {
            "raw_active": active,
            "prob": law.c,
            "alignment": float(nets["spectral"][0] @ axes[0]),
        }
        route = m.route(test, law)
        w = m.initial(law)[0].sum(-1)[(test.n > 0).sum(-1)]
        w = w / w.sum(1, keepdim=True)
        for kind, est in nets.items():
            tag = mode if kind == "spectral" else mode + "_" + kind
            proj = h.project(test.x, est)
            p = m.marginal(h.components(h.hidden(proj, test.o), route), w)
            v = h.expanded(proj, test.o, route, w)
            max_error = max(max_error, h.agree(p, v))
            values["tool"][tag] = p.view(-1, 2)
            if kind == "spectral":
                values["tool"][mode + "_direct"] = v.view(-1, 2)
            values["general"][tag] = s.combine(
                (2 * g.A * (plain.x @ est[0])).sigmoid()[..., None], plain.mean
            ).squeeze(-1)
    rows = {"meta": meta}
    for mode in ("random", "separate"):
        rows[mode] = {
            k: s.grade(values[k], {}, y, max_error, mode)
            for k, y in (("general", plain.y), ("tool", t.y.view(-1, 2)))
        }
    return rows


def wiring(seed):
    return {
        "seed": seed,
        "rows": {key: task(seed + 10000 * j, key) for j, key in enumerate(FAULTS)},
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for k in FAULTS:
        rows = [w["rows"][k] for w in wires]
        test[k] = {
            plan: {
                kind: s.summary([r[plan][kind] for r in rows], plan)
                for kind in ("general", "tool")
            }
            for plan in ("random", "separate")
        }
        test[k]["est"] = {
            plan: {
                v: sum(r["meta"][plan][v] for r in rows) / len(rows)
                for v in ("raw_active", "alignment")
            }
            for plan in PLANS
        }
    wins = {}
    kept = {}
    for plan in ("random", "separate"):
        wins[plan] = {
            k: all(
                s.robust(test[k][plan][kind], ref)
                for kind in ("general", "tool")
                for ref in ("fixed", "together")
            )
            for k in FAULTS
        }
        kept[plan] = all(
            test["clean"][plan][kind]["arms"][ref]["single"]["delta"]
            >= -0.005 * test["clean"][plan][kind]["n"]
            for kind in ("general", "tool")
            for ref in ("fixed", "together")
        )
    passes = {
        "random": kept["random"] and wins["random"]["raw"],
        "separate": kept["separate"]
        and all(wins["separate"][k] for k in ("raw", "decoded")),
    }
    candidate = any(
        passes[p] and all(s.robust(test[k][p]["tool"], p + "_direct") for k in FAULTS)
        for p in passes
    )
    return {
        "wires": wires,
        "test": test,
        "wins": wins,
        "kept": kept,
        "passes": passes,
        "candidate": candidate,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
