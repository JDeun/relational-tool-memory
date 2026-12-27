"""BIGNOSE. Calibrate a report's hidden polarity with selective confirmation."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_bowfin as b
import torch

d, f, o, D = b.d, b.f, b.o, b.D
MODES = ("adaptive", "raw", "one", "two", "three")
PATHS = ("native", "input", "direct")
SPLITS = ("train", "valid", "test")


def schedule(base, count=8):
    rows = b.schedule(base, count)
    used = []
    for row in rows:
        row["calibration"] = {name: row["net"] + i for i, name in enumerate(SPLITS, 41)}
        for part in row.values():
            used.extend(part.values() if isinstance(part, dict) else (part,))
    if len(used) != len(set(used)) or not all(
        base <= seed < base + 1000 for seed in used
    ):
        raise ValueError("seed overlap")
    return rows


class Device:
    """Private simulator. Only actually queried rows expose a response."""

    def __init__(self, polarity, noise):
        self._polarity = polarity
        self._noise = noise
        self.calls = torch.zeros(len(polarity), dtype=torch.long)

    def ask(self, rows):
        index = self.calls[rows]
        if (index >= 3).any():
            raise ValueError("calibration limit")
        result = self._polarity[rows] * self._noise[rows, index]
        self.calls[rows] += 1
        return result


class Sample(NamedTuple):
    world: d.World
    polarity: torch.Tensor
    noise: torch.Tensor


def draw(env, basis, split, n):
    original = b.draw(env[split], basis, n)
    g = f.rng(env["calibration"][split])
    polarity = (1 - 2 * torch.randint(2, (n,), generator=g)).to(D)
    # Paired exogenous errors, private to the simulator. No report table is
    # materialized. Each new policy creates an independent query interface.
    noise = (1 - 2 * (torch.randint(8, (n, 3), generator=g) == 0).long()).to(D)
    raw = d.Inputs(original.visible.x, original.visible.report * polarity)
    return Sample(original._replace(visible=raw), polarity, noise)


def correct(raw, mode, ask):
    if mode not in MODES:
        raise ValueError("unknown correction")
    rows = torch.ones(len(raw), dtype=torch.bool)
    if mode == "raw":
        return raw.clone()
    first = ask(rows)
    if mode == "one":
        return raw * first
    total = first + ask(rows)
    if mode == "two":
        return raw * total.sign()
    if mode == "three":
        return raw * (total + ask(rows)).sign()
    disputed = total == 0
    if disputed.any():
        total[disputed] = ask(disputed)
    return raw * total.sign()


def observe(sample, mode):
    device = Device(sample.polarity, sample.noise)
    visible = sample.world.visible
    report = correct(visible.report, mode, device.ask)
    return d.Inputs(visible.x, report), device.calls


def predict(stack, data, clean, params):
    """Frozen weights. A zero report explicitly bypasses the residual."""
    chosen = data.report != 0
    baseline = d.linear(clean.h3, params["native"])
    scores = {"native": baseline.clone(), "direct": baseline.clone()}
    heads = params["input"]
    inputs = baseline.new_empty(len(baseline))
    if (~chosen).any():
        x = data.x[~chosen]
        inputs[~chosen] = (d.linear(x, heads[0]) + d.linear(x, heads[1])) / 2
    if chosen.any():
        s = data.report[chosen]
        inputs[chosen] = d.conditional(data.x[chosen], s, heads)
        for key, fn in (("native", b.residual), ("direct", b.transform)):
            changed = fn(clean.h1[chosen], s, params["uv"])
            scores[key][chosen] = d.linear(b.upper(stack, changed)[1], params["native"])
    scores["input"] = inputs
    return {k: f.sign(v) for k, v in scores.items()}


@torch.no_grad()
def commit(stack, sample, params):
    primary, calls = observe(sample, "adaptive")
    all_bits, checks = b.commit(stack, primary, params)
    clean = d.route(stack, primary)
    modes = {"adaptive": {k: all_bits[k] for k in PATHS}}
    costs = {"adaptive": calls}
    ignored = {}
    for mode in MODES[1:]:
        data, costs[mode] = observe(sample, mode)
        modes[mode] = predict(stack, data, clean, params)
        ignored[mode] = int((data.report == 0).sum())
        if mode == "three" and not f.equal(primary.report, data.report):
            raise ArithmeticError("early stopping changed the majority")
    if not all(f.equal(modes["adaptive"][k], modes["three"][k]) for k in PATHS):
        raise ArithmeticError("majority bit mismatch")
    if ignored["two"] != int((calls == 3).sum()):
        raise ArithmeticError("selective third check")
    d.check_clean(stack, primary, clean)
    checks["ignored_two"] = ignored["two"]
    checks["saved_checks"] = int((costs["three"] - calls).sum())
    return primary, all_bits, checks, modes, costs


def compare(sample, target, modes, costs):
    result = {}
    for group, mask in (
        ("all", torch.ones_like(sample.polarity, dtype=torch.bool)),
        ("positive", sample.polarity == 1),
        ("negative", sample.polarity == -1),
    ):
        per = {}
        for mode in MODES:
            calls = costs[mode]
            record = {
                "tools": int(mask.sum()),
                "checks": int(calls[mask].sum()),
                "thirds": int((mask & (calls == 3)).sum()),
                "saved_vs_three": int((costs["three"][mask] - calls[mask]).sum()),
                "direct_disagreement": int(
                    (mask & (modes[mode]["native"] != modes[mode]["direct"])).sum()
                ),
            }
            for path in PATHS:
                ref = modes["adaptive"][path] == target
                hit = modes[mode][path] == target
                record[path + "_hit"] = int((mask & hit).sum())
                record[path + "_fixed"] = int((mask & ref & ~hit).sum())
                record[path + "_lost"] = int((mask & hit & ~ref).sum())
            per[mode] = record
        result[group] = per
    return result


def trial(env):
    stack = o.t.make(env["net"])
    basis = d.axes(env["axes"])
    training_cost = {}

    def examples(split, n):
        sample = draw(env, basis, split, n)
        visible, calls = observe(sample, "adaptive")
        training_cost[split] = int(calls.sum())
        return visible, d.reveal(sample.world)[1]

    params, training = b.train(
        stack, env, examples("train", 512), examples("valid", 128)
    )
    sample = draw(env, basis, "test", 512)
    primary, bits, checks, modes, costs = commit(stack, sample, params)
    # Only now are the questions generated. Both evaluators regenerate the
    # same question from the same seed. No answers return to any policy.
    target = d.reveal(sample.world)[1]
    groups = d.evaluate(sample.world._replace(visible=primary), bits)
    return {
        "seeds": env,
        "training": training,
        "calibration_cost": training_cost,
        "groups": groups,
        "audit": checks,
        "policies": compare(sample, target, modes, costs),
    }


def summarize(rows):
    result = {}
    for group in rows[0]["policies"]:
        result[group] = {}
        for mode in MODES:
            values = [row["policies"][group][mode] for row in rows]
            totals = {k: sum(r[k] for r in values) for k in values[0]}
            for path in PATHS:
                gaps = [r[path + "_fixed"] - r[path + "_lost"] for r in values]
                totals[path + "_gap"] = sum(gaps)
                totals[path + "_loo"] = sum(gaps) - max(gaps)
            result[group][mode] = totals
    return result


def study(envs):
    rows = [trial(env) for env in envs]
    checks = d.audit(rows)
    for tag in ("saved_checks", "ignored_two", "early_disagreement"):
        checks[tag] = sum(r["audit"][tag] for r in rows)
    return {
        "rows": rows,
        "groups": d.summary(rows),
        "policies": summarize(rows),
        "audit": checks,
        "change_threshold": o.TOL,
        "calibration_cost": {
            k: sum(r["calibration_cost"][k] for r in rows) for k in ("train", "valid")
        },
        "note": "Groups compare BOWFIN arms using the adaptive report. Correct and error there refer to the corrected report. Policies compare frozen readouts by true device polarity. Fixes, losses, gaps and minimum leave-one-environment-out gaps favor adaptive over the named policy separately within each path. Checks count past calibration calls per policy, excluding the common current report. Two bypasses the residual at a tie and averages the input logits. Three and adaptive must give identical reports and bits. All policies use fresh interfaces to the same per-tool exogenous noise.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2709001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
