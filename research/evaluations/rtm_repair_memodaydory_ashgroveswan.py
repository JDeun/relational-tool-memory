"""Factor archive uncertainty from a shared conditional cause table."""

import json

import rtm_repair_memodaydory_frostmarshdove as classic
import torch
from rtm_repair_memodaydory_fircrestauk import (
    STEPS,
    ZERO,
    a,
    agree,
    archive,
    b,
    base,
    collect,
    e,
    error,
    rank,
    targets,
)

SEEDS = range(354101001, 354101009)


def safe(p):
    return p.clamp_min(1.0e-100)


def normalize(x, axis, fallback):
    z = x.sum(axis, keepdim=True)
    return torch.where(z > 0, x / safe(z), fallback)


def ordinary(x):
    return x.flatten(0, 1)


def read(j, mask, tab):
    return base.answers(j.sum(1), mask, tab)


def collapse(joint, mass):
    # joint: history, hypothesis, cause, interpretation, wire, mode
    j = joint.sum(2)
    k = normalize(joint.sum((1, 4)), 1, mass)
    return j, k


def condition(j):
    return j / safe(j.sum((2, 3, 4), keepdim=True))


def release(j, k):
    return j[:, :, None] * k[:, None, :, :, None, :]


def loss_cells(branch):
    # branch = h,c,s,m marginal before discarding a dependence on h.
    size = branch.sum(2)
    a0, a1 = size.unbind(1)
    x, y = (branch / safe(size[:, :, None])).unbind(1)
    return a0 * a1 / safe(a0 + a1) * (x - y).abs().sum(1)


def certificate(independent, projected, branch):
    j = independent.sum(2)
    parts = loss_cells(branch)
    actual = 0.5 * (independent - projected).abs().sum((1, 2, 4))
    overlap = 0.5 * (independent.sum(1) - projected.sum(1)).abs().sum((1, 3))
    x, y = (j / safe(j.sum(3, keepdim=True))).unbind(1)
    lost = parts * 0.5 * (x - y).abs().sum(2)
    err = max(error(parts, actual), error(lost, overlap), error(j, projected.sum(2)))
    return parts, lost, err


def push(x, f):
    flow = x * f
    return x - flow + flow.flip(-1)


def shared_update(v, k, r, f, prior):
    # v[h,s,i,m] is already weighted by the posterior branch probability.
    amount = v.sum(3)
    restore = (r * amount).sum(1)
    retain = amount.sum(1) - restore
    causes = k * retain[:, None] + prior * restore[:, None]
    knext = normalize(push(causes, f), 1, prior)
    # Contract c once for both hypotheses. No h by c by i temporary.
    original = (k * f).sum(1)
    reset = (prior * f).sum(1)
    prob = (1 - r) * original[:, None] + r * reset[:, None]
    return push(v, prob[:, :, :, None]), knext


class Strategy:
    train_keys = ("memory", "split", "output", "blind", "single", "wide")
    controls = ("masked", "negative")

    def __init__(self):
        self.rule = classic.Rule()

    def correction(self, kind, q, initial, old, current, z, w):
        x = self.rule.encode(
            q.flatten(),
            initial.flatten(),
            ordinary(old),
            ordinary(current),
            z.flatten(),
            kind,
        )
        g = self.rule.activation(x, w)
        if kind == "negative":
            g = -g
        if kind == "output":
            corrected = self.rule.current(ordinary(current), g).reshape_as(current)
            g = g * 0
        else:
            corrected = current
        return corrected, g

    def risk(self, branch, j, t, ctx):
        return loss_cells(branch)

    def action(self, key):
        return "shared"


def forget(now, prev, z, coeff, fade):
    info = torch.stack(
        (
            torch.ones_like(z),
            2 * z - 1,
            now.square().sum(-1),
            (now - prev).abs().sum(-1),
        ),
        -1,
    )
    return (fade * (info @ coeff).sigmoid())[:, :, None, None]


def simulate(
    data,
    core,
    parts,
    w,
    strategy,
    kind="memory",
    *,
    trace=None,
    details=None,
    limit=20,
    inject=-1,
):
    rule = strategy.rule
    if kind in ("split", "wide", "single"):
        return classic.simulate(
            data,
            core,
            parts,
            w,
            rule,
            "memory" if kind == "split" else kind,
            stop=limit,
        )[:2]
    dense = kind in ("external", "impulse")
    pa, pb, odds = parts
    n = len(pa)
    init = torch.stack([odds.sigmoid(), (-odds).sigmoid()], 1)
    signs, obs, masks, tabs = [data[k] for k in (1, 3, 4, 5)]
    scale, lag, fade = pa.new_tensor(core[:3]).sigmoid() * pa.new_tensor(
        [0.8, 0.8, 0.5]
    )
    coeff = pa.new_tensor(core[3:])
    prior = pa.new_tensor(base.MASS)[None, :, None, None]
    j = torch.stack([pa, pb], 1) * init[:, :, None, None, None]
    k = prior.expand(n, 9, 2, 2)
    if dense:
        joint = release(j, k)
    outputs = []
    history = []
    for t in range(limit):
        like = obs[:, t, None]
        if dense:
            j = joint.sum(2)
            old_cause = joint.sum((3, 4, 5)) / safe(j.sum((2, 3, 4))[:, :, None])
            evidence = joint * like[:, :, None]
            total = evidence.sum((1, 2, 3, 4, 5))
            post = evidence / safe(total[:, None, None, None, None, None])
            obs_joint = post.sum(2)
            now = post.sum((3, 4, 5)) / safe(obs_joint.sum((2, 3, 4))[:, :, None])
        else:
            evidence = j * like
            total = evidence.sum((1, 2, 3, 4))
            obs_joint = evidence / safe(total[:, None, None, None, None])
            old_cause = torch.einsum("bhsm,bcsm->bhc", condition(j).sum(3), k)
            now = torch.einsum("bhsm,bcsm->bhc", condition(obs_joint).sum(3), k)
        old = condition(j)
        current = condition(obs_joint)
        q = obs_joint.sum((2, 3, 4))
        z = (old * like).sum((2, 3, 4))
        readout, g = strategy.correction(kind, q, init, old, current, z, w)
        output = read(q[:, :, None, None, None] * readout, masks[:, t], tabs[:, t])
        outputs.append(output)
        history.append(q[:, 0])
        r = forget(now, old_cause, z, coeff, fade)
        f = base.switches(pa, scale, lag, signs[:, t + 2 : t + 5, 40].flip(-1))[
            ..., None
        ]
        flow = rule.rate(g, dense)
        if dense:
            refreshed = (
                post * (1 - r[:, :, None, :, None, :])
                + obs_joint[:, :, None]
                * prior[:, None, :, :, None, :]
                * r[:, :, None, :, None, :]
            )
            v = classic.redistribute(ordinary(refreshed), flow, True).reshape_as(
                refreshed
            )
            edge = f.expand(n, 9, 2, 2)
            kernel = torch.where(
                torch.eye(2, dtype=torch.bool), 1 - edge[..., None], edge[..., None]
            )
            full = torch.einsum("bhcswi,bcsij->bhcswj", v, kernel)
            j, k = collapse(full, prior)
            branch = full.sum(4)
            independent = branch[:, :, :, :, None, :] * normalize(j, 3, 0.1)[:, :, None]
            projected = release(j, k)
            if details is not None:
                cells, missing, err = certificate(independent, projected, branch)
                values = [
                    err,
                    error(full.sum(2), independent.sum(2)),
                    error(branch.sum(2), j.sum(3)),
                ]
                if t + 1 < limit:
                    a1 = independent.sum(2) * obs[:, t + 1, None]
                    a2 = projected.sum(2) * obs[:, t + 1, None]
                    t1 = a1.sum((1, 2, 3, 4))
                    t2 = a2.sum((1, 2, 3, 4))
                    assert min(t1.min(), t2.min()) > 0
                    a1 = a1 / t1[:, None, None, None, None]
                    a2 = a2 / t2[:, None, None, None, None]
                    values.extend(
                        (
                            error(t1, t2),
                            error(a1.sum((2, 3, 4)), a2.sum((2, 3, 4))),
                            agree(
                                read(a1, masks[:, t + 1], tabs[:, t + 1]),
                                read(a2, masks[:, t + 1], tabs[:, t + 1]),
                            ),
                        )
                    )
                details.append((cells, missing, max(values)))
            joint = projected if kind == "external" or t == inject else independent
        else:
            v = classic.redistribute(ordinary(obs_joint), flow, False).reshape_as(
                obs_joint
            )
            j, k = shared_update(v, k, r, f, prior)
        if trace is not None:
            assert total.min() > 0 and j.min() >= -1e-14 and k.min() >= -1e-14
            assert (k.sum(1) - 1).abs().max() < 1e-10 and error(
                j.sum((2, 3, 4)), q
            ) < 1e-10
            assert j[0].numel() + k[0].numel() == 116
            trace.append((j, k, q, z, flow, r))
    return torch.stack(outputs, 1), torch.stack(history, 1)


def train(first, n, core, coef, rule):
    data, sealed, records = collect(first, n, coef)
    parts = archive(records, coef)
    start = ZERO.clone()
    start[:32] = 0.35 * torch.sin(torch.arange(32, dtype=start.dtype) + 1)
    fixed = simulate(data, core, parts, ZERO, rule)[0]
    y = torch.eye(4, dtype=start.dtype)[targets(sealed, fixed)]
    gamma = {}
    for tag in ("flat", "full"):
        curve = [
            (e.simulate(data, core, tag, parts, g)[0] - y)
            .square()
            .sum(-1)
            .mean()
            .item()
            for g in b.GRID
        ]
        gamma[tag] = (
            next(
                g
                for g, loss in zip(b.GRID, curve, strict=True)
                if loss <= min(curve) + 1e-12
            ),
            curve,
        )
    params = {}
    journal = {}
    for key in rule.train_keys:

        def loss(v, kind=key):
            pred = simulate(data, core, parts, v, rule, kind)[0]
            return rule.rule.criterion(pred, y) + 0.0001 * v.square().sum()

        with torch.enable_grad():
            w = start.clone().requires_grad_()
            opt = torch.optim.Adam([w], lr=0.03)
            curve = []
            for step in range(STEPS):
                opt.zero_grad()
                objective = loss(w)
                objective.backward()
                assert torch.isfinite(w.grad).all()
                curve.append(objective.item())
                if step == 0:
                    with torch.no_grad():
                        d = torch.cos(torch.arange(36, dtype=w.dtype))
                        d = d / d.norm()
                        ref = ((loss(w + d * 1e-5) - loss(w - d * 1e-5)) / 2e-5).item()
                        grad = (w.grad @ d).item()
                        assert abs(grad - ref) < 1.0e-6
                opt.step()
        params[key] = w.detach()
        journal[key] = (curve, grad, ref)
    return params, journal, gamma


def audit(data, core, parts, w, strategy):
    tape = []
    reference = []
    details = []
    y, s = simulate(data, core, parts, w, strategy, trace=tape)
    direct, trust = simulate(
        data, core, parts, w, strategy, "external", trace=reference, details=details
    )
    errors = [agree(y, direct), error(s, trust)]
    errors.extend(
        error(u, v)
        for row, ref in zip(tape, reference, strict=True)
        for u, v in zip(row, ref, strict=True)
    )
    for t in range(1, 21):
        truncated = [
            v if v is None or j == 0 else v[:, : t + 4] if j == 1 else v[:, :t]
            for j, v in enumerate(data)
        ]
        out = []
        part, level = simulate(truncated, core, parts, w, strategy, trace=out, limit=t)
        errors.extend((agree(part, y[:, :t]), error(level, s[:, :t])))
        errors.extend(error(u, v) for u, v in zip(out[-1], tape[t - 1], strict=True))
    errors.extend(row[2] for row in details)
    hashes = [b.fingerprint(list(row)) for row in tape]
    changes = [(row[4] - 0.1).abs().max().item() for row in tape]
    metrics = [[a.tolist(), b0.tolist()] for a, b0, _ in details]
    return y, s, direct, changes, errors, hashes, metrics


def interventions(data, core, parts, w, rule, split, split_trust, errors):
    cuts = []
    for t in range(20):
        y, s = simulate(data, core, parts, w, rule, "impulse", inject=t)
        early = min(t + 2, 20)
        errors.extend(
            [
                agree(y[:, :early], split[:, :early]),
                error(s[:, :early], split_trust[:, :early]),
            ]
        )
        delta = (rank(y) != rank(split)).sum(1)
        cuts.append(
            [
                0.0 if early == 20 else error(y[:, early:], split[:, early:]),
                delta.tolist(),
            ]
        )
    return cuts


@torch.no_grad()
def study(seeds, rule=None):
    if rule is None:
        rule = Strategy()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    params, journal, gamma = train(first + 80000, n, core, coef, rule)
    data, sealed, records = collect(first, n, coef)
    parts = archive(records, coef)
    w = params["memory"]
    y, s, direct, changes, errors, hashes, metrics = audit(data, core, parts, w, rule)
    pred = {"memory": y, "external": direct}
    for key, v in params.items():
        if key != "memory":
            pred[key] = simulate(data, core, parts, v, rule, key)[0]
    for key in rule.controls:
        pred[key] = simulate(data, core, parts, w, rule, key)[0]
    off, level = simulate(data, core, parts, ZERO, rule)
    pred["off"] = off
    split, split_trust = simulate(data, core, parts, w, rule, "split")
    pred["split_same"] = split
    pred["split_off"] = simulate(data, core, parts, ZERO, rule, "split")[0]
    pred["wide_same"] = simulate(data, core, parts, w, rule, "wide")[0]
    pred["single_same"] = simulate(data, core, parts, w, rule, "single")[0]
    pred["global"] = e.simulate(data, core, "flat", parts, gamma["flat"][0])[0]
    pred["wide_global"] = e.simulate(data, core, "full", parts, gamma["full"][0])[0]
    pred["wide_off"] = e.simulate(data, core, "full", parts, 0)[0]
    pred["trust_only"] = b.forward([parts[0], *data[1:]], core, "flat", 0)
    pred["adjust"] = b.forward(data, core, "full", 0)
    base_off, base_level = e.simulate(data, core, "flat", parts, 0)[:2]
    errors.extend(
        [
            agree(pred["split_off"], base_off),
            error(simulate(data, core, parts, ZERO, rule, "split")[1], base_level),
            agree(y[:, :2], split[:, :2]),
            error(s[:, :2], split_trust[:, :2]),
            agree(y[:, :1], off[:, :1]),
            agree(pred["adjust"], simulate(data, core, parts, ZERO, rule, "single")[0]),
            agree(pred["wide_off"], simulate(data, core, parts, ZERO, rule, "wide")[0]),
        ]
    )
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    errors.append(
        agree(
            pred["adjust"],
            a.r.forward(data, core, torch.zeros(80, dtype=y.dtype), "memory", 1.0),
        )
    )
    pred["calibrated"] = a.r.forward(
        data, models["calibrated"], torch.zeros(80, dtype=y.dtype), "memory", 1.0
    )
    cuts = interventions(data, core, parts, w, rule, split, split_trust, errors)
    corrected = archive(records, coef, True)
    fixed, qs, _, _, proof, repaired, _ = audit(data, core, corrected, w, rule)
    errors.extend(proof)
    pred["repair"] = fixed
    pred["repair_off"] = simulate(data, core, corrected, ZERO, rule)[0]
    pred["repair_direct"] = b.forward([corrected[0], *data[1:]], core, "flat", 0)
    for tag, old, levels, signatures in (
        (False, y, s, hashes),
        (True, fixed, qs, repaired),
    ):
        tape = []
        again, q = simulate(
            data, core, archive(records, coef, tag), w, rule, trace=tape
        )
        assert torch.equal(again, old) and torch.equal(q, levels)
        assert signatures == [b.fingerprint(list(v)) for v in tape]
    assert max(errors) < 1e-10
    for v in pred.values():
        rank(v)
    gold = targets(sealed, y)
    return {
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "trust": s.tolist(),
        "prior": parts[2].sigmoid().tolist(),
        "restored": qs.tolist(),
        "off": level.tolist(),
        "projection": metrics,
        "split_trust": split_trust.tolist(),
        "changes": changes,
        "errors": errors,
        "cuts": cuts,
        "states": [hashes, repaired],
        "fit": coef.tolist(),
        "damage": [sum(bits) for _, bits, _ in records],
        "mass": [z for _, _, z in records],
        "training": journal,
        "gamma": gamma,
        "params": {k: v.tolist() for k, v in params.items()},
        "common": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
