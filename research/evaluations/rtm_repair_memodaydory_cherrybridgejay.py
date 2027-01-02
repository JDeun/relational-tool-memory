"""Select a transfer rate for each source wire after observing its likelihood."""

import json

import rtm_repair_memodaydory_frostmarshdove as previous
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
    compact_step,
    e,
    error,
    norm,
    rank,
    targets,
    transport,
)

SEEDS = range(352701001, 352701009)


def neighbor(v):
    return 0.5 * (v[..., base.GROUP[1], :] + v[..., base.GROUP[2], :])


def redistribute(v, rate, dense):
    if dense:
        eye = torch.eye(10, dtype=v.dtype)
        matrix = 0.5 * (eye[base.GROUP[1]] + eye[base.GROUP[2]])
        assert (matrix.sum(0) == 1).all() and (matrix.sum(1) == 1).all()
        leaving = rate[:, None] * v
        out = (1.0 - rate[:, None]) * v + matrix @ leaving
    else:
        leaving = v * rate
        out = v - leaving + neighbor(leaving)
    with torch.no_grad():
        assert (v.sum(-2) - out.sum(-2)).abs().max() < 1.0e-10
    return out


class Rule(previous.Rule):
    def encode(self, q, start, old, raw, z, key):
        if key in ("blind", "masked"):
            q = q * 0 + 0.5
            start = start * 0 + 0.5
        if key == "frozen":
            q = start
        one = torch.ones_like(raw)
        innovation = (raw - old) / (raw + old + 1.0e-8)
        centered = (2 * q - 1)[:, None, None, None] * one
        delta = (q - start)[:, None, None, None] * one
        mass = (2 * z - 1)[:, None, None, None] * one
        if key == "observed":
            return torch.stack(
                [
                    one,
                    raw.square(),
                    innovation.abs(),
                    mass * innovation,
                    raw,
                    innovation,
                    mass,
                    raw * mass,
                ],
                -1,
            )
        return torch.stack(
            [
                one,
                centered,
                delta,
                centered * innovation,
                raw,
                innovation,
                mass,
                centered * raw,
            ],
            -1,
        )

    def current(self, raw, g):
        alt = neighbor(raw)
        tilt = (alt - raw) / (alt + raw).clamp_min(1.0e-100)
        x = raw * (g * tilt).exp()
        return x / x.sum((1, 2, 3), keepdim=True)

    def controls(self):
        return (*super().controls(), "shared", "frozen")


def simulate(data, core, parts, w, rule, key="memory", track=None, stop=20, cut=-1):
    if key == "previous":
        return previous.simulate(data, core, parts, w, previous.Rule())
    if key in ("prior_fit", "prior_same"):
        sign = parts[2]
        parts = (parts[0], parts[0], torch.full_like(sign, 1000.0))
    # A compact path carries 36 cause entries and 40 wire entries per branch.
    single = key == "single"
    dense = key in ("single", "wide", "external")
    logged = key != "external"
    pa, pb, odds = parts
    p = data[0] if single else torch.cat((pa, pb))
    signs, obs, masks, tabs = [
        data[i] if single else torch.cat([data[i], data[i]]) for i in (1, 3, 4, 5)
    ]
    s0 = odds.sigmoid()
    init = torch.ones_like(s0) if single else torch.cat((s0, (-odds).sigmoid()))
    weights = init
    alpha = odds
    scale, lag, fade = p.new_tensor(core[:3]).sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    coeff = p.new_tensor(core[3:])
    m = p.new_tensor(base.MASS)[None, :, None, None]
    if dense:
        state = p[:, None] * m[..., None]
    else:
        left = p.sum(2)[:, None] * m
        right = norm(p, 2)
    answers = []
    series = []
    changes = []
    for t in range(stop):
        if dense:
            before = state.sum(3)
            old_wire = state.sum(1)
            y = state * obs[:, t, None]
            z = y.sum((1, 2, 3, 4))
            full = y / z[:, None, None, None, None]
            post = full.sum(3)
            raw = full.sum(1)
        else:
            before = left
            old_wire = before.sum(1)[:, :, None, :] * right
            post, right, z = compact_step(left, right, obs[:, t])
            raw = post.sum(1)[:, :, None, :] * right
        if not single:
            u, v = z.chunk(2)
            if logged:
                alpha = alpha + (u.log() - v.log())
                weights = torch.cat((alpha.sigmoid(), (-alpha).sigmoid()))
            else:
                temp = weights * z
                q1, q2 = temp.chunk(2)
                weights = temp / torch.cat([q1 + q2, q1 + q2])
        x = rule.encode(weights, init, old_wire, raw, z, key)
        g = rule.activation(x, w)
        if key == "pooled":
            g = g.mean(-1, keepdim=True).expand_as(g)
        if key == "shared":
            g = g.mean((1, 2), keepdim=True).expand_as(g)
        if key == "negative":
            g = -g
        if t == cut:
            g = g * 0
        if key == "output":
            raw = rule.current(raw, g)
            g = g * 0
        ans = base.answers(raw, masks[:, t], tabs[:, t])
        wt = weights if single else weights.chunk(2)[0]
        if key in ("prior_fit", "prior_same"):
            assert (wt == 1).all()
        answers.append(ans if single else e.mix(ans, wt))
        series.append(wt)
        now = post.sum((2, 3))
        prev = before.sum((2, 3))
        info = torch.stack(
            [
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - prev).abs().sum(1),
            ],
            1,
        )
        rate = (fade * (info @ coeff).sigmoid())[:, None, None, None]
        f = base.switches(p, scale, lag, signs[:, t + 2 : t + 5, 40].flip(-1))
        edge = f[..., None].expand(-1, -1, -1, 2)
        flow = rule.rate(g, dense)
        if dense:
            u = (
                full * (1 - rate[..., None])
                + full.sum(1, keepdim=True) * m[..., None] * rate[..., None]
            )
            v = redistribute(u, flow, True)
            kernel = torch.where(
                torch.eye(2, dtype=torch.bool), 1 - edge[..., None], edge[..., None]
            )
            state = torch.einsum("bcswi,bcsij->bcswj", v, kernel)
            if key == "external":
                prior_cause = state.sum(3)
                prior_wire = norm(state.sum(1), 2)
                state = prior_cause[:, :, :, None] * prior_wire[:, None]
        else:
            after = post * (1 - rate) + post.sum(1, keepdim=True) * m * rate
            v = redistribute(right, flow, False)
            left, right = transport(after, v, edge)
        if track is not None:
            assert (
                z.min() > 0
                and edge.min() >= 0.02 - 1e-12
                and edge.max() <= 0.82 + 1e-12
            )
            assert key in ("memory", "external") and flow.min() >= 0 and flow.max() <= 1
            L, R = (prior_cause, prior_wire) if dense else (left, right)
            assert L.min() >= -1e-14 and R.min() >= -1e-14
            assert (L.sum((1, 2, 3)) - 1).abs().max() < 1e-10 and (
                R.sum(2) - 1
            ).abs().max() < 1e-10
            track.append((L, R, weights, flow, z))
            changes.append((flow - 0.1).abs().max().item())
    return torch.stack(answers, 1), torch.stack(series, 1), changes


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
    for key in rule.training_keys():

        def loss(v, kind=key):
            pred = simulate(data, core, parts, v, rule, kind)[0]
            return rule.criterion(pred, y) + 0.0001 * v.square().sum()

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


def audit(data, core, parts, w, rule):
    tape = []
    reference = []
    y, s, shifted = simulate(data, core, parts, w, rule, track=tape)
    direct, trust, _ = simulate(data, core, parts, w, rule, "external", track=reference)
    errors = [agree(y, direct), error(s, trust)]
    errors.extend(
        error(u, v)
        for row, ref in zip(tape, reference, strict=True)
        for u, v in zip(row, ref, strict=True)
    )
    # Recompute each prefix without access to future observations or signs.
    for t in range(1, 21):
        truncated = [
            v if v is None or j == 0 else v[:, : t + 4] if j == 1 else v[:, :t]
            for j, v in enumerate(data)
        ]
        out = []
        part, level, _ = simulate(truncated, core, parts, w, rule, track=out, stop=t)
        errors.extend((agree(part, y[:, :t]), error(level, s[:, :t])))
        errors.extend(error(u, v) for u, v in zip(out[-1], tape[t - 1], strict=True))
    hashes = [b.fingerprint(list(v)) for v in tape]
    return y, s, direct, shifted, errors, hashes


@torch.no_grad()
def study(seeds, rule=None):
    if rule is None:
        rule = Rule()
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
    y, s, direct, changes, errors, hashes = audit(data, core, parts, w, rule)
    pred = {"memory": y, "external": direct}
    for key, v in params.items():
        if key != "memory":
            pred[key] = simulate(data, core, parts, v, rule, key)[0]
    for key in rule.controls():
        pred[key] = simulate(data, core, parts, w, rule, key)[0]
    errors.append(
        agree(
            simulate(data, core, parts, ZERO, rule, "prior_same")[0],
            b.forward([parts[0], *data[1:]], core, "flat", 0),
        )
    )
    off, level, _ = simulate(data, core, parts, ZERO, rule)
    pred["off"] = off
    pred["negative"] = simulate(data, core, parts, w, rule, "negative")[0]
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
            agree(off, base_off),
            error(level, base_level),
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
    cuts = []
    for t in range(20):
        cut = simulate(data, core, parts, w, rule, cut=t)[0]
        errors.append(agree(y[:, : t + 1], cut[:, : t + 1]))
        delta = (rank(cut) != rank(y)).sum(1)
        cuts.append([error(y, cut), delta.tolist()])
    corrected = archive(records, coef, True)
    fixed, qs, _, _, proof, repaired = audit(data, core, corrected, w, rule)
    errors.extend(proof)
    pred["repair"] = fixed
    pred["repair_off"] = simulate(data, core, corrected, ZERO, rule)[0]
    pred["repair_direct"] = b.forward([corrected[0], *data[1:]], core, "flat", 0)
    for tag, old, levels, signatures in (
        (False, y, s, hashes),
        (True, fixed, qs, repaired),
    ):
        tape = []
        again, q, _ = simulate(
            data, core, archive(records, coef, tag), w, rule, track=tape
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
