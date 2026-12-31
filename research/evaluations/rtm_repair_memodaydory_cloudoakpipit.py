"""Match training when removing the absolute mode index and the credibility inputs."""

import json

import rtm_repair_memodaydory_fircrestauk as first_trial
import torch
from rtm_repair_memodaydory_fircrestauk import (
    STEPS,
    ZERO,
    a,
    agree,
    archive,
    audit,
    b,
    collect,
    e,
    error,
    rank,
    targets,
)

SEEDS = range(352301001, 352301009)


class Rule(first_trial.Rule):
    def features(self, q, start, old, post, z, blind):
        x = super().features(q, start, old, post, z, blind)
        cross = x[..., 1] * (post - old)
        return torch.cat([x[..., :3], cross[..., None], x[..., 4:]], -1)

    def alternate(self):
        return first_trial.Rule()

    def training_keys(self):
        return (*first_trial.LEARN, "observed", "prior_fit", "previous")

    def controls(self):
        return ("masked", "pooled", "prior_same")


class Substitute:
    def __init__(self, parent, key):
        self.rule = parent
        self.key = key

    def features(self, q, start, old, post, z, blind):
        x = self.rule.features(q, start, old, post, z, blind)
        if self.key == "observed":
            m = 2 * post - 1
            x = torch.stack(
                [
                    torch.ones_like(m),
                    m.square(),
                    (post - old).abs(),
                    (post - old) * (2 * z - 1)[:, None],
                    m,
                    post - old,
                    (2 * z - 1)[:, None].expand_as(m),
                    m * (2 * z - 1)[:, None],
                ],
                -1,
            )
        return x

    def activation(self, x, w):
        g = self.rule.activation(x, w)
        return g.mean(-1, keepdim=True).expand_as(g) if self.key == "pooled" else g

    def transition(self, f, g):
        return self.rule.transition(f, g)


def run_variant(data, core, parts, v, rule, key):
    actual = key
    if key == "masked":
        actual = "blind"
    elif key in ("prior_same", "prior_fit"):
        pa, _, odds = parts
        parts = (pa, pa, torch.full_like(odds, 1000.0))
        actual = "memory"
    elif key == "previous":
        rule = rule.alternate()
        actual = "memory"
    elif key in ("observed", "pooled"):
        rule = Substitute(rule, key)
        actual = "memory"
    return first_trial.simulate(data, core, parts, v, rule, actual)


def simulate(data, core, parts, w, rule, key="memory", **kw):
    if key in ("prior_same", "prior_fit", "observed", "previous", "masked", "pooled"):
        return run_variant(data, core, parts, w, rule, key)
    return first_trial.simulate(data, core, parts, w, rule, key, **kw)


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
