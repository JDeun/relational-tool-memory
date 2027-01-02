"""ISABELLINE. A relationship visible in two transverse projections together."""

import json

import rtm_repair_memodaydory_woodcreeper as c
import torch

g = c.g
SEEDS = {
    "marker": (range(10101601, 10101613), 1.5),
    "null": (range(10101901, 10101913), 0.0),
}
ARMS = ("plain_write", "write", "removed", "reverse", "output", "linear", "products")


def perpendicular(axes):
    q = torch.linalg.qr(axes.T).Q
    return torch.eye(axes.size(1), dtype=g.D) - q @ q.T


def direction(seed, axes):
    rng = torch.Generator().manual_seed(seed + 1600000)
    return c.t.normalize(perpendicular(axes) @ torch.randn(8, dtype=g.D, generator=rng))


def mark(data, origin, vector, seed, paired):
    # Generator only. A pair of counterfactual commands shares the same event J.
    rng = torch.Generator().manual_seed(seed)
    k = 2 if paired else 1
    j = (
        2 * torch.randint(2, (len(origin) // k,), generator=rng) - 1
    ).repeat_interleave(k)
    return data._replace(
        x=data.x + torch.stack((j, j * origin), 1)[:, :, None] * vector
    )


def calibrate(seed, axes, frame, vector):
    data, _, truth = c.t.world(seed + 1610000, 2048, axes)
    x = mark(data, truth.source, vector, seed + 1620000, False).x @ perpendicular(
        frame.axes
    )
    moment = (x[:, 0].T * truth.source) @ x[:, 1] / len(x)
    values, basis = torch.linalg.eigh((moment + moment.T) / 2)
    return values[-1].clamp_min(0).sqrt() * basis[:, -1]


def event(seed, j, axes, frame, table, vector, training):
    ep, truth = c.episode(
        seed, j, axes, frame, table, training, 1024 if training else 256
    )
    origin = truth.source * c.LAWS[j][0]
    base = seed + 1700000 + 5000 * j + int(training) * 2000
    data = mark(ep.data, origin, vector, base, not training)
    return ep._replace(data=data), truth


def posterior(data, frame, table, belief, est, receipt):
    # Condition on the recorded inspection only. The sign of the eigenvector cancels.
    p, q = (data.x @ est).unbind(1)
    mean = table[1][c.w.a.cell(data.history), 0, 0]
    new = torch.stack(((1 - mean) * (p - q).cosh(), (1 + mean) * (p + q).cosh()), 1)
    like, z = c.w.evidence(data, frame)
    mass = torch.zeros_like(new)
    vote = torch.zeros_like(new)
    for j, (selection, meaning, _) in enumerate(c.LAWS):
        a = new if selection > 0 else new.flip(1)
        b = like if meaning > 0 else like.flip(1)
        sign = z if meaning > 0 else z.flip(2)
        weight = belief[j] * c.LIKE[j, receipt, None] * a * b
        mass += weight
        vote += weight * sign.diagonal(dim1=1, dim2=2)
    total = mass.sum(1)
    return c.Reading(
        vote.sum(1) / total, (mass[:, 1] - mass[:, 0]) / total, vote / mass
    )


def features(net, frame, data, plan, base, updated, mask, backend):
    state = c.prefix(net, frame, data, plan, backend)
    h = {}
    out = {}
    for key in ARMS[:5]:
        reading = base if key == "plain_write" else updated
        kind = "write" if key == "plain_write" else key
        h[key], out[key] = c.update(net, frame, state, reading, mask, kind)
    x, y = data.x[mask].unbind(1)
    signal = torch.stack((base.score, base.source), 1)[mask]
    out["linear"] = torch.cat((x, y, signal), 1)
    out["products"] = torch.cat(
        (out["linear"], (x[:, :, None] * y[:, None, :]).flatten(1)), 1
    )
    return (*state, *h.values()), out


def prepare(ep, frame, table, est):
    belief = c.adapt(ep)
    plan = c.decision(ep.data, frame, table, belief)
    receipt = ep.ask(plan.gain > c.PRICE)
    base = c.read(plan, receipt)
    mask = (receipt != 0) & (base.score.abs() < 0.25)
    updated = posterior(ep.data, frame, table, belief, est, receipt)
    return plan, receipt, base, mask, updated


def fit(seed, net, axes, frame, table, vector, est):
    targets = []
    rows = {k: [] for k in ARMS}
    for j in range(8):
        ep, truth = event(seed, j, axes, frame, table, vector, True)
        plan, _, base, mask, updated = prepare(ep, frame, table, est)
        _, blocks = features(net, frame, ep.data, plan, base, updated, mask, g.mat_step)
        targets.append(2 * truth.y[mask].double() - 1 - base.score[mask])
        for key, h in blocks.items():
            rows[key].append(h)
    target = torch.cat(targets)
    return {k: c.ridge(torch.cat(h), target) for k, h in rows.items()}, len(target)


def evaluate(net, frame, table, est, weights, ep):
    plan, receipt, base, mask, updated = prepare(ep, frame, table, est)
    arms = {
        "direct": base.score,
        "select": torch.where(mask, updated.score, base.score),
        "every": updated.score,
    }

    def run(current, select, backend):
        state, blocks = features(
            net, frame, ep.data, plan, base, current, select, backend
        )
        pred = {}
        for key, f in blocks.items():
            score = base.score.clone()
            score[select] += c.w.b.design(f) @ weights[key]
            pred[key] = score
        return (*state, *blocks.values(), *pred.values()), pred

    clean, raw = run(base, mask, g.mat_step)
    trace, model = run(updated, mask, g.mat_step)
    withdrawn, restored = run(base, mask, g.mat_step)
    replay, again = run(updated, mask, g.mat_step)
    assert c.w.b.restored(clean, withdrawn) and c.w.b.restored(trace, replay)
    assert torch.equal(raw["write"], restored["write"]) and torch.equal(
        model["write"], again["write"]
    )
    alt, other = run(updated, mask, g.expansion)
    error = max(
        (u - v).abs().max().item() for u, v in zip(trace, alt, strict=True) if u.numel()
    )
    assert error < g.TOL
    assert all(torch.equal(other[k] > 0, score > 0) for k, score in model.items())
    arms.update(model)
    arms["expanded"] = other["write"]
    return (
        arms,
        mask,
        receipt != 0,
        error,
        int(((model["write"] > 0) != (raw["write"] > 0)).sum()),
    )


def grade(answers, mask, buy, truth, error, changes):
    ok = {k: (y > 0) == truth.y for k, y in answers.items()}
    correct = {k: y.double().reshape(-1, 2).sum(1) for k, y in ok.items()}
    pairs = {k: (y == 2).double() for k, y in correct.items()}

    def compare(a, b):
        return {
            metric: {
                "delta": int((v[a] - v[b]).sum()),
                "best_delta": int((v[a] - v[b]).max()),
            }
            for metric, v in (("correct", correct), ("pairs", pairs))
        }

    rows = {}
    for k, v in answers.items():
        rows[k] = {
            "correct": int(correct[k].sum()),
            "pairs": int(pairs[k].sum()),
            "inside": c.w.b.contrast(answers["direct"] > 0, v > 0, truth.y, mask),
            "vs_write": compare("write", k),
        }
    return {
        "n": len(mask),
        "active": int(mask.sum()),
        "queries": int(buy.sum()),
        "changes": changes,
        "max_error": error,
        "arms": rows,
        "evidence": compare("select", "direct"),
    }


def weighted(rows):
    return {
        k: {
            m: sum(
                float(p) * row["arms"][k][m]
                for p, row in zip(c.PRIOR, rows, strict=True)
            )
            for m in ("correct", "pairs")
        }
        for k in rows[0]["arms"]
    }


def study(seeds, scale, angle=35):
    wires = []
    rows = {label: [] for label in c.LABELS}
    for seed in seeds:
        axes, frame, table, _ = c.w.train(seed, angle)
        true = direction(seed, axes)
        vector = scale * true
        est = calibrate(seed, axes, frame, vector)
        net = g.Dory(*g.fixture(seed, rows=1, length=2)[:2], g.recurrent)
        weights, n = fit(seed, net, axes, frame, table, vector, est)
        batch = []
        for j, label in enumerate(c.LABELS):
            ep, truth = event(seed, j, axes, frame, table, vector, False)
            answers, mask, buy, error, changes = evaluate(
                net, frame, table, est, weights, ep
            )
            item = grade(answers, mask, buy, truth, error, changes)
            batch.append(item)
            rows[label].append(item)
        wires.append(
            {
                "seed": seed,
                "train": n,
                "magnitude": est.norm().item(),
                "alignment": abs(float(true @ c.t.normalize(est)))
                if est.norm()
                else None,
                "weighted": weighted(batch),
            }
        )
    by_law = {k: c.aggregate(v) for k, v in rows.items()}
    total = c.aggregate(list(by_law.values()))
    scores = weighted(list(by_law.values()))

    def summary(a, b):
        def metric(m):
            delta = scores[a][m] - scores[b][m]
            values = [row["weighted"][a][m] - row["weighted"][b][m] for row in wires]

            def contrast(row):
                return (
                    row["evidence"][m]
                    if a == "select"
                    else row["arms"][b]["vs_write"][m]
                )

            return {
                "delta": delta,
                "wins": sum(v > 0 for v in values),
                "min_leave_wiring": delta - max(values),
                "min_leave_pair": delta
                - max(
                    float(p) * contrast(row)["best_delta"]
                    for p, row in zip(c.PRIOR, by_law.values(), strict=True)
                ),
                "worst_law_leave_pair": min(
                    contrast(row)["delta"] - contrast(row)["best_delta"]
                    for row in by_law.values()
                ),
            }

        return {m: metric(m) for m in ("correct", "pairs")}

    signal = summary("select", "direct")
    compare = {k: summary("write", k) for k in scores if k != "write"}
    return {
        "seeds": list(seeds),
        "scale": scale,
        "angle": angle,
        "by_law": by_law,
        "wires": wires,
        "weighted": scores,
        "raw": total,
        "signal": signal,
        "write": compare,
        "restored": True,
        "signal_pass": signal["correct"]["wins"] == len(wires)
        and all(m["min_leave_wiring"] > 0 for m in signal.values()),
        "write_pass": all(
            m["min_leave_wiring"] > 0
            and m["min_leave_pair"] > 0
            and m["worst_law_leave_pair"] > 0
            for v in compare.values()
            for m in v.values()
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {k: study(*v) for k, v in SEEDS.items()},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
