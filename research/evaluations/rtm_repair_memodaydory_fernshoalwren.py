"""Exact local reachability under a single compressed relational write."""

import json
from hashlib import sha256
from itertools import product

import numpy as np
import rtm_repair_memodaydory_cloversandswift as d
import torch
from rtm_repair_memodaydory_cloversandswift import a, joint
from rtm_repair_memodaydory_oceanfieldjay import grade
from rtm_repair_memodaydory_rainforkskua import ACTIONS, base

SEEDS = range(344101001, 344101009)
ANCHOR = 3 * 585
SUBSET = torch.tensor([585 * i for i in range(8)] + [83, 371, 1034, 2719, 3393, 3972])


def acquire(first, coef, models, n):
    # The reader receives likelihoods, history signs, and public answer maps only.
    rows = []
    sealed = []
    context = []
    for i, k in product(range(n), range(8)):
        seed = first + i
        flips = a.model.damage(seed, k, a.model.variant(first, k, i))
        _, ar, logs, p, stream, checks, details = a.observations(
            seed,
            k,
            a.q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            flips,
            models,
            a.choose,
            a.surprise,
        )
        at = details[0] if details else -1
        seq = list(stream)
        if at >= 0:
            seq[at] = checks["calculator"][1]
        before = torch.from_numpy(
            np.stack([d.saved.like(row, mask) for row, mask, _ in stream])
        )
        data, _, _ = a.pending(
            p, ar, [(*entry, {"blank": np.zeros(4)}) for entry in seq]
        )
        rows.append((*data[:7], before[None], None))
        sealed.append((logs, seq))
        context.append((at, tuple(map(bool, flips)), ar))
    return (
        [torch.cat(x) if x[0] is not None else None for x in zip(*rows, strict=True)],
        sealed,
        context,
    )


def targets(sealed, locked):
    # Do not score until all histories and all candidate predictions are fixed.
    grade(
        [
            logs
            + [(r, {"prediction": v}) for (r, _, _), v in zip(seq, pred, strict=True)]
            for (logs, seq), pred in zip(sealed, locked.numpy(), strict=True)
        ]
    )
    labels = []
    for _, seq in sealed:
        trace = []
        for row, _, _ in seq:
            opts = row[4]
            assert len(opts) == 4 and all(
                (opts[i][j] == opts[l][j]) == ((i >> (1 - j) & 1) == (l >> (1 - j) & 1))
                for i, l, j in product(range(4), range(4), range(2))
            )
            trace.append(opts.index(row[1].checked))
        labels.append(trace)
    return torch.tensor(labels)


def rank(p):
    assert (
        torch.isfinite(p).all()
        and p.min() > -1.0e-10
        and (p.sum(-1) - 1).abs().max() < 1.0e-10
    )
    return (p >= p.amax(-1, keepdim=True) - 1.0e-12).to(torch.int8).argmax(-1)


def agree(x, y):
    diff = (x - y).abs().max().item()
    assert diff < 1e-10 and torch.equal(rank(x), rank(y))
    return diff


def fit(first, coef, models, n):
    training, count = d.training(first + 80000, coef, n, models)
    x = d.collect(training, models["adjust"])
    _, loss, err = joint.examples(training, models["adjust"])
    diag = {"checks": count, "dense": err}
    for k in ("real", "once"):
        w, curve, diff = joint.fit(x[..., d.FIELDS[k]], loss, "rel")
        assert diff < 1e-6
        models[k] = w
        diag[k] = [curve, diff]
    return diag


def combine(parts):
    # Four blocks, paired in lexicographic order. Preserve indivisible joint answers.
    x = parts.flatten(1, 2)
    left = (x[:, 0, :, None] + x[:, 1, None, :]).flatten(1, 2)
    right = (x[:, 2, :, None] + x[:, 3, None, :]).flatten(1, 2)
    return (left[:, :, None] + right[:, None, :]).flatten(1, 2)


def forecast(data, core, t, total, Q):
    # The next likelihood depends only on the preserved wiring marginal.
    p, e, _, obs, masks, tabs, _, _, _ = data
    n = len(p)
    prior = p.new_tensor(base.MASS)
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    weighted = Q * total[..., None, None, None]
    start = weighted.sum(-1)
    assert (start - start[:, :, :, :1]).abs().max() < 1e-10
    old = start[:, :, :, 3].sum((1, 2))
    raw = weighted * obs[:, t + 1].transpose(-1, -2)[:, :, :, None, None, :]
    for part in (weighted.sum(-2), raw.sum(-2)):
        assert (part - part[:, :, :, 3:4]).abs().max() < 1.0e-10
    z = raw.sum((1, 2, 4, 5))
    assert (z - z[:, :1]).abs().max() < 1e-10
    assert z.min() > 0
    post = raw / z[:, 0, None, None, None, None, None]
    now = combine(post.sum(-1))
    info = torch.stack(
        (
            torch.ones_like(now[..., 0]),
            (2 * z[:, :1] - 1).expand(-1, len(ACTIONS)),
            now.square().sum(-1),
            (now - old[:, None]).abs().sum(-1),
        ),
        -1,
    )
    f = fade * (info @ p.new_tensor(core[3:])).sigmoid()
    flip = base.switches(p, scale, lag, e[:, t + 3 : t + 6, 40].flip(-1))
    trans = torch.where(
        torch.eye(2, dtype=torch.bool), 1 - flip[..., None, None], flip[..., None, None]
    )

    def endpoints(joint):
        # Keep unnormalized class contributions and total evidence separately.
        moved = 0.9 * joint + 0.05 * (
            joint[..., base.GROUP[1]] + joint[..., base.GROUP[2]]
        )
        after = torch.einsum("brckig,birdc->brckgd", moved, trans)
        contribution = after * obs[:, t + 2, :, None, None]
        split = (
            contribution[..., None, :, :]
            * torch.eye(2, dtype=p.dtype)[None, :, None, None, :, None, None]
        )

        def repeat(x):
            return x[:, t + 2].repeat_interleave(4 * joint.shape[3], 0)

        result = base.answers(split.flatten(0, 3), repeat(masks), repeat(tabs)).reshape(
            n, 2, 2, joint.shape[3], 4
        )
        parts = torch.cat((result, contribution.sum((-1, -2))[..., None]), -1)
        return combine(parts) if joint.shape[3] == 8 else parts.sum((1, 2))

    carried = endpoints(post)
    reset = endpoints(
        post[:, :, :, 3:4].sum(-2, keepdim=True)
        * prior[None, None, None, None, :, None]
    )
    mixed = carried + (reset - carried) * f[..., None]
    assert mixed[..., 4].min() > 0
    y = mixed[..., :4] / mixed[..., 4:]
    assert (y.sum(-1) - 1).abs().max() < 1e-10
    return y


def dense(data, core, t, total, Q):
    table = d.shared.branches(total, Q)
    blocks = torch.stack(
        [
            table[:, :, :, r, :, m].index_select(1, idx)
            for (r, m), idx in zip(
                product(range(2), repeat=2), ACTIONS[SUBSET].T, strict=True
            )
        ],
        -1,
    )
    return d.shared.predictions(
        data, core, t, blocks.unflatten(-1, (2, 2)).transpose(3, 4)
    )


def evaluate(data, models):
    core = models["adjust"]
    recent = base.forward(data, core, None, "factor_pick_recent", 0.0)
    full = a.r.forward(data, core, torch.zeros(80, dtype=data[0].dtype), "memory", 1.0)
    steps = []

    def save(t, f, total, Q):
        if t >= 18:
            return
        n = len(total)
        picks = {
            "recent": torch.full((n,), ANCHOR),
            "off": torch.zeros(n, dtype=torch.long),
        }
        for key in ("real", "once"):
            choices = d.decide("fit_" + key, torch.as_tensor(models[key]), f, total)
            picks[key] = choices.flatten(1) @ torch.tensor([512, 64, 8, 1])
        # Retrospective two-step scoring operator. No future response enters picks.
        y = forecast(data, core, t, total, Q)
        near, far = dense(data, core, t, total, Q)
        checks = [
            agree(y, joint.forecast(data, core, t, total, Q)),
            agree(y[:, SUBSET], far),
            agree(y[:, ANCHOR], recent[:, t + 2]),
            agree(near, recent[:, t + 1, None].expand_as(near)),
        ]
        digest = sha256(y.numpy().tobytes()).hexdigest()
        ranks = rank(y)
        probs = {k: y[torch.arange(n), j] for k, j in picks.items()}
        probs["direct"] = full[:, t + 2]
        # The minimum for each hypothetical gold answer is computed before grading.
        eye = torch.eye(4, dtype=y.dtype)
        counts = torch.stack([(ranks == i).sum(1) for i in range(4)], 1)
        floor = torch.stack([(y - r).square().sum(-1).amin(1) for r in eye], 1)
        steps.append(
            {
                "combinations": counts.tolist(),
                "floor": floor.tolist(),
                "choices": {k: v.tolist() for k, v in picks.items()},
                "probabilities": {k: v.tolist() for k, v in probs.items()},
                "errors": checks,
                "hash": digest,
            }
        )

    ref = d.saved.forward(
        data,
        core,
        None,
        "factor_wire_history_teacher",
        0.0,
        policy=d.previous.teacher,
        coach=save,
    )
    agree(ref, recent)
    assert len(steps) == 18
    return recent, steps


def study(seeds):
    first = seeds[0]
    n = len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    models, _ = a.r.train(first + 60000, coef, n)
    diag = fit(first, coef, models, n)
    data, sealed, context = acquire(first, coef, models, n)
    recent, steps = evaluate(data, models)
    labels = targets(sealed, recent)
    return {
        "training": diag,
        "steps": steps,
        "gold": labels.tolist(),
        "histories": [[at, any(flips)] for at, flips, _ in context],
        "fit": coef.tolist(),
        "weights": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
