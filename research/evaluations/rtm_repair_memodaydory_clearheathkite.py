"""Reassign two wire distributions to a singleton cause and its complement."""

import json
from hashlib import sha256

import torch
from rtm_repair_memodaydory_maplebrooktern import base, collect, state
from rtm_repair_memodaydory_tealhavenlark import (
    Rule,
    a,
    agree,
    all_paths,
    archive,
    as_parts,
    audit,
    bank,
    blocks,
    compact,
    cut,
    error,
    full,
    learned,
    mix,
    norm,
    primary,
    rank,
    sample,
    take,
    targets,
    top,
)

SEEDS = range(366301001, 366301009)


def group(c, key):
    return torch.stack(
        [torch.where(key, c, 0.0).sum(1), torch.where(key, 0.0, c).sum(1)], 1
    )


def mask(first):
    return torch.arange(9)[None, :, None, None] == first[:, None]


def factors(post, cond, key, rate, prior, edge):
    # Retention uses the current group. A reset draws from the complete wire marginal.
    by = group(post, key)
    retained = post * (1 - rate)
    u = torch.stack(
        [torch.where(key, retained, 0.0), torch.where(key, 0.0, retained)], -1
    )
    u = u + rate[..., None] * prior[..., None] * by.permute(0, 2, 3, 1)[:, None]
    moved = 0.9 * cond + 0.1 * state.neighbor(cond)
    U = torch.cat((u * (1 - edge[..., None]), (u * edge[..., None]).flip(3)), -1)
    V = torch.cat((moved, moved.flip(-1)), 1).permute(0, 2, 4, 1, 3)
    return U, V


def compress(U, V, key):
    left = U.sum(-1)
    block = group(U, key[..., None])
    signals = (block.permute(0, 2, 3, 1, 4) @ V).permute(0, 3, 1, 4, 2)
    return left, norm(signals, 3)


def full_step(joint, rate, prior, edge):
    prior = prior.unsqueeze(3)
    moved = (1 - rate[..., None]) * joint + rate[..., None] * prior * joint.sum(
        1, keepdim=True
    )
    moved = state.redistribute(moved, joint.new_full((len(joint), 2), 0.1), True)
    f = edge.expand(-1, -1, -1, 2)
    kernel = torch.where(torch.eye(2, dtype=torch.bool), 1 - f[..., None], f[..., None])
    return torch.einsum("bcswi,bcsij->bcswj", moved, kernel)


def run(data, core, p, ids, limit=20, dense=False, select=None):
    # ids holds a cause per history. Selection receives only the just-computed transition.
    scale, lag, fade = p.new_tensor(core[:3]).sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    prior = p.new_tensor(base.MASS)[None, :, None, None]
    left = prior * p.sum(2)[:, None]
    right = norm(p, 2)[:, None].repeat(1, 2, 1, 1, 1)
    pick = ids[:, None, None].expand(-1, 2, 2)
    key = mask(pick)
    result = []
    for t in range(limit):
        obs = data[3][:, t]
        if dense:
            x = left.unsqueeze(3) * torch.where(
                key.unsqueeze(3), right[:, :1], right[:, 1:]
            )
            observed = x * obs[:, None]
            z = observed.sum((1, 2, 3, 4))
            joint = observed / z[:, None, None, None, None]
            post = joint.sum(3)
            raw = joint.sum(1)
        else:
            value = right * obs[:, None]
            cond = norm(value, 3)
            evidence = value.sum(3)
            joint = left * torch.where(key, evidence[:, :1], evidence[:, 1:])
            z = joint.sum((1, 2, 3))
            post = joint / z[:, None, None, None]
            raw = (group(post, key).unsqueeze(3) * cond).sum(1)
        assert z.min() > 0
        ans = base.answers(raw, data[4][:, t], data[5][:, t])
        now = post.sum((2, 3))
        prev = left.sum((2, 3))
        info = torch.stack(
            [
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - prev).abs().sum(1),
            ],
            1,
        )
        rate = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[:, None, None, None]
        edge = base.switches(p, scale, lag, data[1][:, t + 2 : t + 5, 40].flip(-1))[
            ..., None
        ]
        if dense:
            w = full_step(joint, rate, prior, edge)
            if select is not None:
                pick = select.dense(w, pick)
            key = mask(pick)
            left = w.sum(3)
            right = norm(group(w, key.unsqueeze(3)), 3)
            rec = left.unsqueeze(3) * torch.where(
                key.unsqueeze(3), right[:, :1], right[:, 1:]
            )
            assert (
                error(rec.sum(1), w.sum(1)) < 1.0e-10
                and error(rec.sum(3), left) < 1.0e-10
            )
        else:
            u, v = factors(post, cond, key, rate, prior, edge)
            if select is not None:
                pick = select.small(u, v, pick)
            key = mask(pick)
            left, right = compress(u, v, key)
        assert (left.sum((1, 2, 3)) - 1).abs().max() < 1.0e-10
        result.append((ans, z, left, right, pick))
    return tuple(torch.stack(rows, 1) for rows in zip(*result, strict=True))


def match(actual, other, errors):
    errors.append(agree(actual[0], other[0]))
    errors.extend(error(a, b) for a, b in zip(actual[1:4], other[1:4], strict=True))
    assert torch.equal(actual[4], other[4])


def panel(data, core, p, errors=None):
    ids = torch.arange(9)
    rows = []
    for k in ids:
        picks = k.expand(len(p))
        actual = run(data, core, p, picks)
        if errors is not None:
            match(actual, run(data, core, p, picks, dense=True), errors)
        rows.append(actual[0])
    return torch.stack(rows, 1)


def trace(v):
    return [
        sha256(
            b"".join(a[:, t].contiguous().numpy().tobytes() for a in v[2:])
        ).hexdigest()
        for t in range(20)
    ]


class Cause(Rule):
    def fit(self, first, n, coef, core):
        data, sealed, _ = collect(first + 90000, n, coef)
        grid = panel(data, core, data[0])
        y = torch.eye(4, dtype=grid.dtype)[targets(sealed, grid[:, 0])]
        cost = (grid - y[:, None]).square().sum(-1).mean((0, 2))
        self.best = int(top(-cost[None])[0])
        self.worst = int(top(cost[None])[0])
        self.select = None
        return {"cost": cost.tolist(), "best": self.best, "worst": self.worst}

    def controls(self, *args):
        return {}

    def examine(self, data, core, p, corrected, pred, errors):
        choices = panel(data, core, p, errors)
        ids = torch.full((len(p),), self.best, dtype=torch.long)
        pred.update({"cause_" + str(i): z for i, z in enumerate(choices.unbind(1))})
        pred["worst"] = choices[:, self.worst]
        pred["trained"] = choices[:, self.best]
        pred["unlinked"] = run(
            data, core, torch.full_like(p, 1.0 / 40), ids, select=self.select
        )[0]
        indexes = torch.arange(len(p))

        def check(x):
            z = run(data, core, x, ids, select=self.select)
            other = run(data, core, x, ids, dense=True, select=self.select)
            match(z, other, errors)
            for t in range(1, 21):
                partial = run(
                    cut(data, indexes, t), core, x, ids, t, select=self.select
                )
                match(partial, [v[:, :t] for v in z], errors)
            return z, other[0]

        z, reference = check(p)
        fixed, direct = check(corrected)
        for x, expected in ((p, z), (corrected, fixed)):
            replay = run(data, core, x, ids, select=self.select)
            assert all(torch.equal(q, r) for q, r in zip(expected, replay, strict=True))
        pred.update(memory=z[0], external=reference, repair_memory=fixed[0])
        pred.update(self.controls(data, core, p, ids, z, errors))
        errors.extend(
            (agree(z[0][:, 0], pred["pooled"][:, 0]), agree(fixed[0], direct))
        )
        if self.select is None:
            errors.append(agree(pred["memory"], pred["trained"]))
        return {
            "states": [trace(z), trace(fixed)],
            "picks": z[4].tolist(),
            "corrected_picks": fixed[4].tolist(),
        }


@torch.no_grad()
def study(seeds, design=None):
    if design is None:
        design = Cause()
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
        archive_split=y,
        archive_external=direct,
        six=six[0][:, 0],
        pooled=pooled[0][:, 0],
        neutral=missing[0][:, 0],
    )
    variants = design.extra(data, core, stats, grid, six, x, params, errors)
    pred.update(variants)
    corrected = bank(records, coef, True)
    which, repaired, qt, zt, restored, _ = audit(data, core, corrected, design, errors)
    pred["repair_archive"] = repaired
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
    repaired_start = (corrected["w"][:, :, None, None, None] * corrected["p"]).sum(1)
    record = design.examine(data, core, avg_start, repaired_start, pred, errors)
    for prob in pred.values():
        rank(prob)
    rank(grid[0])
    assert max(errors) < 1.0e-10
    gold = targets(sealed, pred["memory"])
    return dict(
        search=visits,
        stream_error=gap,
        gold=gold.tolist(),
        predictions={k: v.tolist() for k, v in pred.items()},
        checks=calls,
        opportunities=paths,
        flags=flags,
        trust=x[..., 10].tolist(),
        damage=[sum(bits) for _, bits, _ in records],
        choice=sel.tolist(),
        fixed_choice=which.tolist(),
        indexes={k: v.tolist() for k, v in indexes.items()},
        archive_states=[tape, restored],
        **record,
        bank={k: v.tolist() for k, v in stats.items() if k != "centers"},
        grid=grid[0].tolist(),
        weights=grid[1][..., 0].tolist(),
        reference=six[1][:, 0].tolist(),
        errors=errors,
        fit=coef.tolist(),
        training=journal,
        partition_fit=training,
        params={k: v.tolist() for k, v in params.items()},
        common={k: v.tolist() for k, v in models.items()},
        fixed=fixed,
        block_train=training_error,
        mean=avg.tolist(),
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
