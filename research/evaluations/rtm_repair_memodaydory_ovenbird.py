"""OVENBIRD. Recover the shared command axis before learning its orientation."""

import json

import rtm_repair_memodaydory_mountainstar as h
import torch
from rtm_repair_memodaydory_mountainstar import A, B, D, m, q, s

SEEDS = range(29301001, 29301009)
NS = (1, 4, 16, 256, 16384)
BASE = h.LAWS["usual"]
RARE = BASE._replace(c=(23 / 32, 1 / 32, 1 / 4))
CONDITIONS = {
    "usual": (BASE, BASE, 0.0),
    "reverse": (BASE, h.LAWS["reverse"], 0.0),
    "erase": (BASE, h.LAWS["erase"], 0.0),
    "aligned": (BASE, BASE, 24 / 25),
    "rare": (RARE, RARE, 0.0),
}


def estimate(d, ask):
    n = len(d.x)

    def read(action, j=0):
        return ask(torch.full((n,), action), torch.full((n,), j))

    a, b = read(4), read(4, 1)
    rho = float((d.t * d.t.roll(1, 1)).mean().clamp(0.01, 0.99).sqrt())
    report = (a + b) / 2
    delta = report.mean() / rho
    active = (a * b).mean() / rho**2
    prior = torch.stack(
        ((active + delta) / 2, (active - delta) / 2, 1 - active)
    ).clamp_min(0.01)
    prior = tuple((prior / prior.sum()).tolist())
    probs = [
        float(((read(i).mean() / rho + 1) / 2).clamp(0.01, 0.99)) for i in (1, 2, 3)
    ]
    return report, m.Law(prior, *probs, rho, B / A)


def moments(x, o, report, law):
    def sym(y):
        z = (x[:, 0].T * y) @ x[:, 1] / len(o)
        return (z + z.T) / 2

    raw = sym(o)
    audited = sym(o * report / law.rho)
    return torch.stack(
        (
            (audited + raw) / (2 * A * B * law.c[0]),
            (audited - raw) / (2 * A * B * law.c[1]),
        )
    )


def spectral(mats):
    vals, vec = torch.linalg.eigh((mats @ mats).sum(0))
    return vec[:, -1], float(vals[-1] - vals[-2])


def lift(u, mats):
    core = u / u.norm()
    z = mats @ core
    sides = z - (z @ core)[:, None] * core
    return torch.cat((core[None], sides / sides.norm(dim=1, keepdim=True)))


def fit(mats, labels, n, axis):
    plain = labels[:n].mean(0)
    plain = plain / plain.norm()
    signed = axis if plain @ axis >= 0 else -axis
    joint = n * plain + 8192 * signed
    return {
        "spectral": lift(signed, mats),
        "plain_first": lift(plain, mats),
        "blend": lift(joint, mats),
    }


def evaluate(nets, base, d, law, truth):
    prob = {}
    estimated = {}
    route = m.route(d, law)
    w = m.initial(law)[0].sum(-1)[(d.n > 0).sum(1)]
    w = w / w.sum(1, keepdim=True)
    err = 0.0
    for name, axes in nets.items():
        z = h.project(d.x, axes)
        prob[name] = m.marginal(h.components(h.hidden(z, d.o), route), w)
        prob["direct_" + name] = h.expanded(z, d.o, route, w)
        err = max(err, h.agree(prob[name], prob["direct_" + name]))
        estimated[name] = s.combine(
            (2 * A * (base.x @ axes[0])).sigmoid()[..., None], base.mean
        ).squeeze(-1)
    grades = s.grade(
        {k: z.view(-1, 2) for k, z in prob.items()},
        {},
        truth.y.view(-1, 2),
        err,
        "spectral",
    )
    return {"general": s.grade(estimated, {}, base.y, 0.0, "spectral"), "tool": grades}


def run(seed, train, test, overlap):
    generator = torch.Generator().manual_seed(seed)
    axes = torch.linalg.qr(torch.randn(8, 3, dtype=D, generator=generator))[
        0
    ].T.contiguous()
    axes[2] = overlap * axes[1] + (1 - overlap**2) ** 0.5 * axes[2]
    d, ask, _ = h.trial(seed + 1000, 4096, axes, train)
    report, law = estimate(d, ask)
    mats = moments(d.x, d.o, report, law)
    axis, gap = spectral(mats)
    plain = q.plain(seed + 2000, 8192, axes[0])
    labels = (s.combine(plain.x, plain.mean) * (2 * plain.y - 1)[..., None]).reshape(
        -1, 8
    )
    base = q.plain(seed + 3000, 1024, axes[0])
    fresh, _, targets = h.trial(seed + 4000, 1024, axes, test)
    full = fit(mats, labels, 16384, axis)["plain_first"]
    rows = {}
    for n in NS:
        models = fit(mats, labels, n, axis)
        models["full_anchor"] = full
        rows[str(n)] = {
            **evaluate(models, base, fresh, law, targets),
            "cosines": {k: (z * axes).sum(1).tolist() for k, z in models.items()},
        }
    return {
        "rows": rows,
        "gap": gap,
        "unoriented": float((axis @ axes[0]).abs()),
        "law": law._asdict(),
    }


def wiring(seed):
    return {
        "seed": seed,
        "data": {
            k: run(seed + 10000 * j, *args)
            for j, (k, args) in enumerate(CONDITIONS.items())
        },
    }


def summarize(items):
    out = {}
    for n in map(str, NS):
        rows = [z["rows"][n] for z in items]
        out[n] = {
            mode: s.summary([r[mode] for r in rows], "spectral")
            for mode in ("general", "tool")
        }
        out[n]["wrong_sign"] = sum(r["cosines"]["spectral"][0] < 0 for r in rows)
    return {
        "gap": sum(z["gap"] for z in items) / len(items),
        "alignment": sum(z["unoriented"] for z in items) / len(items),
        "rows": out,
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {k: summarize([r["data"][k] for r in wires]) for k in CONDITIONS}
    gain = {}
    keep = {}
    wins = True
    for kind in ("general", "tool"):
        rows = [test[k]["rows"]["16"][kind] for k in ("usual", "reverse", "erase")]
        gain[kind] = all(s.robust(row, "plain_first") for row in rows)
        keep[kind] = all(
            row["arms"]["full_anchor"]["single"]["delta"] >= -0.005 * row["n"]
            for row in rows
        )
        if kind == "tool":
            wins = all(s.robust(row, "direct_spectral") for row in rows)
    return {
        "wires": wires,
        "test": test,
        "gain": gain,
        "keep": keep,
        "candidate": all(gain.values()) and all(keep.values()) and wins,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
