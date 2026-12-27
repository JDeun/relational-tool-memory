"""BRISTLEBILL. Test a candidate drift on independent, unlabeled devices."""

import json
import math

import rtm_repair_memodaydory_sunangel as e
import torch
from rtm_repair_memodaydory_sunangel import g, m, s

SEEDS = range(27101001, 27101009)
LAWS = m.LAWS | {
    "small_reverse": m.Law((3 / 8, 3 / 8, 1 / 4)),
    "small_erase": m.Law((3 / 8, 1 / 4, 3 / 8)),
}
MODES = ("fixed", "always", "joint", "command")


def refit(like, start, steps=12):
    prior = start
    for _ in range(steps):
        a = like * prior
        prior = (a / a.sum(1, keepdim=True)).mean(0)
    return prior


def evidence(fit, holdout, start):
    proposal = refit(fit, start)
    ratio = float(((holdout @ proposal).log() - (holdout @ start).log()).sum())
    return proposal, ratio


def calibrate(d, p):
    start = m.probs(p.law)
    density, _ = m.components(d._replace(t=torch.zeros_like(d.t)), p)
    channel = m.initial(p.law)[0].sum(-1)[(d.n > 0).sum(1)] / start
    priors = {"fixed": p}
    trace = {}
    for k, like in (("joint", channel * density), ("command", density)):
        fit, holdout = like.chunk(2)
        proposal, ratio = evidence(fit, holdout, start)
        use = ratio >= math.log(200)
        trace[k] = {
            "accept": int(use),
            "log_ratio": ratio,
            "proposal": proposal.tolist(),
        }
        if k == "joint" or use:
            full = m.Params(
                p.axis, p.law._replace(c=tuple(refit(like, start).tolist()))
            )
            if k == "joint":
                priors["always"] = full
                baseline, _ = e.adapt(d, p)
                torch.testing.assert_close(
                    torch.tensor(full.law.c, dtype=m.D),
                    torch.tensor(baseline.law.c, dtype=m.D),
                    atol=1e-12,
                    rtol=0,
                )
            if use:
                priors[k] = full
        if not use:
            priors[k] = p
    return priors, trace


def trial(net, priors, d, log, t, comp):
    pred = {}
    err = 0.0
    for k in MODES:
        p = priors[k]
        info = g.create(d, log, t, p)
        z = net.predict(info)[0]
        diff = e.agree(net.predict(info, "expanded")[0], z)
        prob, _, other = m.verify(d, p, log, comp)
        err = max(err, other, diff)
        pred["warm_" + k] = z.view(-1, 2)
        pred["direct_" + k] = prob.view(-1, 2)
    # Grade each candidate against its own fixed reference.
    rows = {}
    for arm in ("warm", "direct"):
        subset = {k: pred[arm + "_" + k] for k in MODES}
        rows[arm] = {
            k: s.grade(
                {k: subset[k], "fixed": subset["fixed"]}, {}, t.y.view(-1, 2), err, k
            )
            for k in MODES[1:]
        }
    return rows


def wiring(seed):
    axis, plain, p = g.prepare(seed, 1.6)
    d, rec, t, _ = g.episode(seed + 3000, 96 * 128, axis, p, m.Law(strength=1.6))
    net = e.fit(p, plain, g.create(d, rec, t, p), "warm")
    rows = {}
    with torch.no_grad():
        for j, (name, law) in enumerate(LAWS.items()):
            law = law._replace(strength=1.6)
            group = m.trial(seed + 30000 + 1000 * j, 1024, axis, law)[0]
            priors, trace = calibrate(group, p)
            args = g.episode(seed + 20000 + 1000 * j, 1024, axis, p, law)
            rows[name] = {"trace": trace, **trial(net, priors, *args)}
    return {"seed": seed, "rows": rows}


def summarize(rows):
    out = {
        "active": {
            k: sum(z["trace"][k]["accept"] for z in rows) for k in ("joint", "command")
        }
    }
    for arm in ("direct", "warm"):
        out[arm] = {}
        for mode in MODES[1:]:
            stats = s.summary([z[arm][mode] for z in rows], mode)
            score = stats["arms"]["fixed"]
            out[arm][mode] = {
                **stats,
                "better": s.robust(stats, "fixed"),
                "safe": score["single"]["delta"] >= -0.001 * stats["n"],
            }
    return out


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {k: summarize([w["rows"][k] for w in wires]) for k in LAWS}
    passed = {
        k: all(
            test[law][arm][k]["better" if law in ("reverse", "erase") else "safe"]
            for law in m.LAWS
            for arm in ("direct", "warm")
        )
        for k in MODES[1:]
    }
    return {"wires": wires, "test": test, "passed": passed}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
