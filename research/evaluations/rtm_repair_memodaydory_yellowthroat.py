"""YELLOWTHROAT. Act on a new tool before trusting a learned transverse relation."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_isabelline as i
import torch
from rtm_repair_memodaydory_isabelline import c, g

SEEDS = {
    "keep": range(10102201, 10102217),
    "flip": range(10102501, 10102517),
    "gone": range(10102801, 10102817),
}
PRIOR = torch.tensor([0.75, 0.125, 0.125], dtype=g.D)
KNOWN = torch.eye(3, dtype=g.D)
LEVELS = (0, 2, 8, 32)
VARIANTS = ("write", "removed", "reverse", "output")


class Record(NamedTuple):
    setting: torch.Tensor
    pair: torch.Tensor


def regime(x, v, origin, seed, mode, paired=False):
    k = 2 if paired else 1
    rng = torch.Generator().manual_seed(seed)
    j = (2 * torch.randint(2, (len(x) // k,), generator=rng) - 1).repeat_interleave(k)
    sign = (1, -1, 0)[mode]
    return x + torch.stack((j * abs(sign), j * origin * sign), 1)[:, :, None] * v


def intervene(seed, vector, mode):
    rng = torch.Generator().manual_seed(seed + 1800000)
    z = torch.randn(32, 2, 8, dtype=g.D, generator=rng)
    setting = 1 - 2 * (torch.arange(len(z)) % 2)
    return Record(setting, regime(z, vector, setting, seed + 1810000, mode))


def likelihood(pair, est, origin):
    p, q = (pair @ est).unbind(1)
    factor = (-(est @ est)).exp()
    return torch.stack(
        (
            factor * (p + origin * q).cosh(),
            factor * (p - origin * q).cosh(),
            torch.ones_like(p),
        ),
        1,
    )


def adapt(record, est, n):
    obs = likelihood(record.pair[:n], est, record.setting[:n])
    return (PRIOR.log() + obs.log().sum(0)).softmax(0)


def counter(record):
    setting = record.setting.clone()
    setting[-1] *= -1
    return Record(setting, record.pair)


def joint(data, frame, table, belief, est, prob):
    # Reweight the latent O before mapping to source and command. Do not
    # average already-normalized estimates from different latent worlds.
    mean = table[1][c.w.a.cell(data.history), 0, 0]
    l = likelihood(data.x, est, -1)
    base = torch.stack(
        ((1 - mean) * (l @ prob), (1 + mean) * (l[:, [1, 0, 2]] @ prob)), 1
    )
    like, z = c.w.evidence(data, frame)
    mass = base.new_zeros(len(base), 3, 2)
    vote = torch.zeros_like(mass)
    for j, (selection, meaning, _) in enumerate(c.LAWS):
        a = base if selection > 0 else base.flip(1)
        b = like if meaning > 0 else like.flip(1)
        signs = z if meaning > 0 else z.flip(2)
        weight = belief[j] * c.LIKE[j, :, None] * (a * b)[:, None, :]
        mass += weight
        vote += weight * signs.diagonal(dim1=1, dim2=2)[:, None, :]
    # Never use the gain of a marker-aware policy. Selection is frozen.
    return c.Plan(mass, vote, None, None)


def task(seed, j, axes, frame, table, vector, training, mode):
    ep, t = c.episode(seed, j, axes, frame, table, training, 1024 if training else 256)
    origin = t.source * c.LAWS[j][0]
    x = regime(
        ep.data.x,
        vector,
        origin,
        seed + 1820000 + 5000 * j + int(training) * 2000,
        mode,
        not training,
    )
    return ep._replace(data=ep.data._replace(x=x)), t


def inspect(ep, frame, table):
    belief = c.adapt(ep)
    plan = c.decision(ep.data, frame, table, belief)
    receipt = ep.ask(plan.gain > c.PRICE)
    return belief, receipt, c.read(plan, receipt).score


def blocks(net, frame, data, plan, receipt, backend):
    state = c.prefix(net, frame, data, plan, backend)
    reading = c.read(plan, receipt)
    mask = torch.ones_like(receipt, dtype=torch.bool)
    h = {k: c.update(net, frame, state, reading, mask, k) for k in VARIANTS}
    return (
        (*state, *(a for a, _ in h.values())),
        {k: b for k, (_, b) in h.items()},
        reading.score,
    )


def train(seed, axes, frame, table, vector, net, est):
    examples = {k: [] for k in VARIANTS}
    targets = []
    for j in range(8):
        ep, t = task(seed, j, axes, frame, table, vector, True, 0)
        belief, receipt, _ = inspect(ep, frame, table)
        plan = joint(ep.data, frame, table, belief, est, KNOWN[0])
        _, out, score = blocks(net, frame, ep.data, plan, receipt, g.mat_step)
        for k, z in out.items():
            examples[k].append(z)
        targets.append(t.y.double() * 2 - 1 - score)
    target = torch.cat(targets)
    return {k: c.ridge(torch.cat(rows), target) for k, rows in examples.items()}


def evaluate(net, weights, frame, table, est, record, ep, mode):
    belief, receipt, direct = inspect(ep, frame, table)

    def plan(p):
        return joint(ep.data, frame, table, belief, est, p)

    def score(p):
        return c.read(plan(p), receipt).score

    arms = {"ignore": direct, "trust": score(KNOWN[0]), "oracle": score(KNOWN[mode])}
    for n in LEVELS:
        arms[str(n)] = score(adapt(record, est, n))
    zero = score(KNOWN[2])
    assert torch.allclose(zero, direct, atol=1e-10, rtol=0)

    def run(log, backend=g.mat_step):
        prob = adapt(log, est, 32)
        state, out, raw = blocks(net, frame, ep.data, plan(prob), receipt, backend)
        pred = {k: raw + c.w.b.design(h) @ weights[k] for k, h in out.items()}
        return (prob, *state, *out.values(), raw, *pred.values()), pred

    bad, old = run(counter(record))
    good, pred = run(record)
    undone, _ = run(counter(record))
    replay, _ = run(record)
    assert c.w.b.restored(bad, undone) and c.w.b.restored(good, replay)
    alt, other = run(record, g.expansion)
    error = max((a - b).abs().max().item() for a, b in zip(good, alt, strict=True))
    assert error < 1e-9 and all(
        torch.equal(pred[k] > 0, other[k] > 0) for k in VARIANTS
    )
    arms.update(pred)
    arms["expanded"] = other["write"]
    arms["damaged"] = old["write"]
    return (
        arms,
        receipt != 0,
        error,
        int(((old["write"] > 0) != (pred["write"] > 0)).sum()),
    )


def grade(pred, buy, error, changed, t):
    correct = {
        k: ((v > 0) == t.y).long().reshape(-1, 2).sum(1) for k, v in pred.items()
    }
    pairs = {k: (v == 2).long() for k, v in correct.items()}
    arms = {}
    for k, v in pred.items():
        arms[k] = {
            "correct": int(correct[k].sum()),
            "pairs": int(pairs[k].sum()),
            "vs_ignore": c.w.b.contrast(
                pred["ignore"] > 0, v > 0, t.y, torch.ones_like(buy)
            ),
            "best": {
                m: {"best_delta": int((out["write"] - out[k]).max())}
                for m, out in (("correct", correct), ("pairs", pairs))
            },
        }
    return {
        "arms": arms,
        "n": len(t.y),
        "queries": int(buy.sum()),
        "max_error": error,
        "changed": changed,
    }


def study(seeds, mode, angle=35):
    rows = {label: [] for label in c.LABELS}
    wires = []
    for seed in seeds:
        axes, frame, table, _ = c.w.train(seed, angle)
        vector = 1.5 * i.direction(seed, axes)
        est = i.calibrate(seed, axes, frame, vector)
        net = g.Dory(*g.fixture(seed, rows=1, length=2)[:2], g.recurrent)
        weights = train(seed, axes, frame, table, vector, net, est)
        record = intervene(seed, vector, mode)
        batch = []
        for j, label in enumerate(c.LABELS):
            ep, t = task(seed, j, axes, frame, table, vector, False, mode)
            row = grade(*evaluate(net, weights, frame, table, est, record, ep, mode), t)
            rows[label].append(row)
            batch.append(row)
        p = {str(n): adapt(record, est, n) for n in LEVELS}
        wires.append(
            {
                "seed": seed,
                "weighted": i.weighted(batch),
                "identified": {k: int(v.argmax() == mode) for k, v in p.items()},
                "posterior": {k: float(v[mode]) for k, v in p.items()},
                "corrected": not torch.equal(p["32"], adapt(counter(record), est, 32)),
            }
        )
    by_law = {k: c.aggregate(v) for k, v in rows.items()}
    scores = i.weighted(list(by_law.values()))
    ids = {str(n): sum(w["identified"][str(n)] for w in wires) for n in LEVELS}

    def compare(a, b, m):
        delta = scores[a][m] - scores[b][m]
        v = [w["weighted"][a][m] - w["weighted"][b][m] for w in wires]
        return {
            "delta": delta,
            "wins": sum(x > 0 for x in v),
            "min_leave_wiring": delta - max(v),
        }

    transfer = {
        k: {m: compare("32", k, m) for m in ("correct", "pairs")}
        for k in ("ignore", "trust")
    }
    write = {}
    for k in scores:
        if k in ("write", "damaged"):
            continue
        write[k] = {}
        for m in ("correct", "pairs"):
            out = compare("write", k, m)
            out["min_leave_pair"] = out["delta"] - max(
                float(p) * row["arms"][k]["best"][m]["best_delta"]
                for p, row in zip(c.PRIOR, by_law.values(), strict=True)
            )
            write[k][m] = out
    reference = ("ignore", "trust", "ignore")[mode]
    gain = transfer[reference]
    ok = (
        gain["correct"]["delta"] >= -0.001 * 512 * len(wires)
        if mode == 2
        else all(z["min_leave_wiring"] > 0 for z in gain.values())
    )
    return {
        "seeds": list(seeds),
        "angle": angle,
        "by_law": by_law,
        "raw": c.aggregate(list(by_law.values())),
        "weighted": scores,
        "wires": wires,
        "ids": ids,
        "transfer": transfer,
        "write": write,
        "restored": True,
        "transfer_pass": ids["32"] >= 15 and ok,
        "write_pass": all(
            v["min_leave_pair"] > 0 and v["min_leave_wiring"] > 0
            for d in write.values()
            for v in d.values()
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {k: study(seeds, m) for m, (k, seeds) in enumerate(SEEDS.items())},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
