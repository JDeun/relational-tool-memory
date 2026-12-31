"""Test whether retaining the most distinct archive hypotheses helps prediction."""

import hashlib
import json

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_clearhazelgull as full
import torch
from rtm_repair_memodaydory_citrusbaytern import (
    a,
    agree,
    archive,
    blocks,
    cut,
    error,
    learned,
    mix,
    norm,
    rank,
    targets,
)
from rtm_repair_memodaydory_pinemoorhawk import sample

SEEDS = range(366101001, 366101009)


def grouping(w, p):
    assert w.shape == (6,) and p.shape == (6, 2, 10, 2)
    assert w.min() > 0 and abs(w.sum() - 1) < 1.0e-10
    assert p.min() >= -1.0e-14 and (abs(p.reshape(6, -1).sum(1) - 1) < 1.0e-10).all()
    left = np.column_stack(
        (
            np.ones(31, dtype=bool),
            ((np.arange(31)[:, None] >> np.arange(5)) & 1).astype(bool),
        )
    )
    take = np.stack((left, ~left), 1) * w
    masses = take.sum(2)
    assert masses.min() > 0
    features = p.reshape(6, -1)
    centers = (take @ features) / masses[:, :, None]
    mean = w @ features
    between = (
        masses.prod(1) / w.sum() * np.square(centers[:, 0] - centers[:, 1]).sum(-1)
    )
    assert np.max(abs(np.sum(masses[:, :, None] * centers, 1) - mean)) < 1.0e-10
    # Independent variance and Gram checks include every candidate.
    spread = np.square(features - mean).sum(-1) @ w
    K = (w[:, None] * features) @ (w[:, None] * features).T
    for i, mask in enumerate(left):
        within = sum(
            w[j] * np.sum((features[j] - centers[i, int(not mask[j])]) ** 2)
            for j in range(6)
        )
        gram = (
            K[np.ix_(mask, mask)].sum() / masses[i, 0]
            + K[np.ix_(~mask, ~mask)].sum() / masses[i, 1]
        )
        assert abs(spread - within - between[i]) < 1.0e-10
        assert abs(gram - w.sum() * (mean @ mean) - between[i]) < 1.0e-10
    fraction = w[0] / masses[:, 0]
    return (
        masses,
        centers.reshape(31, 2, 2, 10, 2),
        between,
        fraction,
        w[0] * (1 - fraction),
    )


def bank(records, coef, corrected=False):
    items = []
    for ar, bits, _ in records:
        if corrected:
            ar = [
                (q, y ^ int(b), sign) for (q, y, sign), b in zip(ar, bits, strict=True)
            ]
        f = full.Filter(ar, coef, "memory", False, False)
        p = np.stack([full.marginal(v) for v in f.b])
        items.append((f.w, p, *grouping(f.w, p)))
    return {
        k: torch.from_numpy(np.stack(col))
        for k, col in zip(
            ("w", "p", "mass", "centers", "variance", "fraction", "risk"),
            zip(*items, strict=True),
            strict=True,
        )
    }


def top(x):
    return (x >= x.amax(1, keepdim=True) - 1.0e-12).to(torch.int8).argmax(1)


def safe(stats, limit):
    allowed = stats["risk"] <= limit
    assert allowed[:, 0].all()
    return top(stats["variance"].masked_fill(~allowed, -torch.inf))


class Rule:
    def fit(self, first, n, coef, core):
        return {}

    def choose(self, stats):
        return top(stats["variance"])

    def others(self, stats):
        s = stats["variance"]
        return {
            "max_sep": top(s),
            "min_sep": top(-s),
            "safe": safe(stats, 0.05),
            "clean": torch.zeros(len(s), dtype=torch.long),
            "whole": torch.full((len(s),), 30, dtype=torch.long),
        }

    def extra(self, *args):
        return {}


def take(x, index):
    return x[torch.arange(len(index)), index]


def as_parts(stats, index):
    mass = take(stats["mass"], index)
    x, y = take(stats["centers"], index).unbind(1)
    return x, y, mass[:, 0].log() - mass[:, 1].log()


def compact(data, core, w, p, steps=20, track=None):
    # Histories x partitions x groups. Each group updates from the same real response.
    n, k, h = w.shape
    idx = torch.arange(n).repeat_interleave(k * h)
    flat = p.flatten(0, 2)
    l = flat.sum(2)[:, None] * flat.new_tensor(blocks.base.MASS)[None, :, None, None]
    r = norm(flat, 2)
    probs = []
    beliefs = []
    normalizers = []
    alpha = w.log()
    for t in range(steps):
        l, r, z, answers = arena.step(data, t, idx, core, l, r, False)
        raw = alpha + z.reshape(n, k, h).log()
        total = raw.logsumexp(2)
        alpha = raw - total[:, :, None]
        now = alpha.exp()
        probs.append((now[..., None] * answers.reshape(n, k, h, 4)).sum(2))
        normalizers.append(total.exp())
        beliefs.append(now)
        if track is not None:
            track.append(
                hashlib.sha256(
                    b"".join(x.contiguous().numpy().tobytes() for x in (l, r, alpha))
                ).hexdigest()
            )
    return [torch.stack(x, 2) for x in (probs, beliefs, normalizers)]


def external(data, core, w, p):
    # Independent full 360-cell direct recurrence, multiplying prior weights by likelihoods.
    n, k, h = w.shape
    visible = [
        p.flatten(0, 2),
        *(
            None
            if v is None or j not in (1, 3, 4, 5, 7)
            else v.repeat_interleave(k * h, 0)
            for j, v in enumerate(data[1:], 1)
        ),
    ]
    scores, z, _ = full.explicit(visible, core)
    likelihood = z.reshape(n, k, h, 20).transpose(2, 3)
    panel = scores.reshape(n, k, h, 20, 4).transpose(2, 3)
    prior = w
    cells = []
    for row in likelihood.unbind(2):
        joint = prior * row
        mass = joint.sum(2)
        assert mass.min() > 0
        prior = joint / mass[:, :, None]
        cells.append((prior, mass))
    beliefs, totals = [torch.stack(seq, 2) for seq in zip(*cells, strict=True)]
    return (beliefs[..., None] * panel).sum(3), beliefs, totals


def all_paths(data, core, stats, errors):
    grid = compact(data, core, stats["mass"], stats["centers"])
    six = compact(data, core, stats["w"][:, None], stats["p"][:, None])
    for w, p, paths in (
        (stats["mass"], stats["centers"], grid),
        (stats["w"][:, None], stats["p"][:, None], six),
    ):
        alt = external(data, core, w, p)
        errors.extend(
            [agree(paths[0], alt[0]), error(paths[1], alt[1]), error(paths[2], alt[2])]
        )
    errors.extend(
        [
            agree(grid[0][:, :, 0], six[0][:, :, 0].expand(-1, 31, -1)),
            error(grid[2][:, :, 0], six[2][:, :, 0]),
        ]
    )
    # At step one the six-way posterior and the implied within-group constant proxy
    # differ exactly by w0 times the difference in the two likelihoods divided by Z.
    obs = data[3][:, 0]
    base = (stats["p"][:, 0] * obs).sum((1, 2, 3))[:, None]
    other = (stats["centers"][:, :, 0] * obs[:, None]).sum((2, 3, 4))
    change = stats["w"][:, :1] * (base - other) / six[2][:, :, 0]
    restored = stats["fraction"] * grid[1][:, :, 0, 0]
    errors.append(error(six[1][:, :, 0, 0] - restored, change))
    return grid, six


def primary(data, core, stats, design):
    sel = design.choose(stats)
    mass = take(stats["mass"], sel)[:, None]
    table = take(stats["centers"], sel)[:, None]
    tape = []
    y, q, z = compact(data, core, mass, table, track=tape)
    return sel, y[:, 0], q[:, 0, :, 0], z[:, 0], tape


def audit(data, core, stats, design, errors):
    sel, y, q, z, tape = primary(data, core, stats, design)
    inputs = as_parts(stats, sel)
    direct, weight, _ = blocks.state.simulate(
        data, core, inputs, blocks.ZERO, blocks.state.Rule(), "external"
    )
    errors.extend([agree(y, direct), error(q, weight)])
    for steps in range(1, 21):
        prefix = cut(data, torch.arange(len(sel)), steps)
        short, belief, _ = compact(
            prefix,
            core,
            take(stats["mass"], sel)[:, None],
            take(stats["centers"], sel)[:, None],
            steps,
        )
        errors.extend(
            [agree(y[:, :steps], short[:, 0]), error(q[:, :steps], belief[:, 0, :, 0])]
        )
    return sel, y, q, z, tape, direct


@torch.no_grad()
def study(seeds, design=None):
    if design is None:
        design = Rule()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    params, journal, avg, fixed, training_error = learned.train(
        first, n, core, coef, learned.Design()
    )
    training = design.fit(first, n, coef, core)
    data, skip, sealed, records, calls, flags, paths, visits, gap = sample(
        first, n, coef, core
    )
    [t[0] for t in calls]
    parts = archive(records, coef)
    errors = []
    (
        x,
        route,
        idx,
        _,
        _,
        _,
    ) = blocks.inspect_route(data, core, parts, params, errors)
    pred, _ = blocks.alternatives(data, core, parts, params, x, idx, avg, fixed, errors)
    pred["router"] = route
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    pred["calibrated"] = a.r.forward(
        data, models["calibrated"], torch.zeros(80, dtype=x.dtype), "memory", 1.0
    )
    stats = bank(records, coef)
    for col, ref in zip(
        parts, as_parts(stats, torch.zeros(len(x), dtype=torch.long)), strict=True
    ):
        errors.append(error(col, ref))
    sel, y, q, z, tape, direct = audit(data, core, stats, design, errors)
    grid, six = all_paths(data, core, stats, errors)
    errors.extend(
        [
            agree(y, take(grid[0], sel)),
            error(q, take(grid[1], sel)[:, :, 0]),
            error(z, take(grid[2], sel)),
            agree(grid[0][:, 0], pred["weighted"]),
            error(grid[1][:, 0, :, 0], x[..., 10]),
        ]
    )
    nrow = len(sel)
    original = stats["p"]
    avg_start = (stats["w"][:, :, None, None, None] * original).sum(1)
    single = avg_start[:, None, None]
    unit = original.new_ones((nrow, 1, 1))
    pooled = compact(data, core, unit, single)
    errors.extend(
        [
            agree(pooled[0][:, 0], full.explicit(data, core)[0]),
            agree(y[:, 0], pred["adjust"][:, 0]),
            error(avg_start, data[0]),
        ]
    )
    missing = compact(data, core, unit, torch.full_like(single, 1.0 / 40))
    basic, _ = blocks.stream(skip, core, parts)
    pred["skip"] = mix(basic, basic[..., 10])
    for i, (t, _, _, _, prob, answer, _) in enumerate(calls):
        errors.extend(
            [
                abs(float(x[i, t, 10]) - prob),
                agree(x.new_tensor(answer), pred["weighted"][i, t]),
            ]
        )
    indexes = design.others(stats)
    pred.update({k: take(grid[0], v) for k, v in indexes.items()})
    pred.update(
        memory=y,
        external=direct,
        six=six[0][:, 0],
        pooled=pooled[0][:, 0],
        neutral=missing[0][:, 0],
    )
    variants = design.extra(data, core, stats, grid, six, x, params, errors)
    pred.update(variants)
    corrected = bank(records, coef, True)
    which, repaired, qt, zt, restored, _ = audit(data, core, corrected, design, errors)
    pred["repair_memory"] = repaired
    repaired0 = compact(
        data, core, corrected["mass"][:, :1], corrected["centers"][:, :1]
    )[0][:, 0]
    pred["repair_clean"] = repaired0
    for flag, choice, ref, trust, obs, hist in (
        (False, sel, y, q, z, tape),
        (True, which, repaired, qt, zt, restored),
    ):
        again = bank(records, coef, flag)
        check, answer, bel, z2, states = primary(data, core, again, design)
        assert (
            torch.equal(check, choice)
            and torch.equal(answer, ref)
            and torch.equal(trust, bel)
        )
        assert torch.equal(obs, z2) and states == hist
    for prob in pred.values():
        rank(prob)
    rank(grid[0])
    assert max(errors) < 1.0e-10
    gold = targets(sealed, y)
    return {
        "search": visits,
        "stream_error": gap,
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "checks": calls,
        "opportunities": paths,
        "flags": flags,
        "trust": x[..., 10].tolist(),
        "damage": [sum(bits) for _, bits, _ in records],
        "choice": sel.tolist(),
        "fixed_choice": which.tolist(),
        "indexes": {k: v.tolist() for k, v in indexes.items()},
        "states": [tape, restored],
        "bank": {k: v.tolist() for k, v in stats.items() if k != "centers"},
        "grid": grid[0].tolist(),
        "weights": grid[1][..., 0].tolist(),
        "reference": six[1][:, 0].tolist(),
        "errors": errors,
        "fit": coef.tolist(),
        "training": journal,
        "partition_fit": training,
        "params": {k: v.tolist() for k, v in params.items()},
        "common": {k: v.tolist() for k, v in models.items()},
        "fixed": fixed,
        "block_train": training_error,
        "mean": avg.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
