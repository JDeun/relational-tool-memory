"""DISCUS. Change only the transition prior using separate paired checks."""

import json
import math
from fractions import Fraction
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_paddlefish as p
import torch

m, b, d, f, o, D = p.m, p.b, p.d, p.f, p.o, p.D
RATES = {"0": 0, "1/4": 1, "1/2": 2, "3/4": 3}
SHIFTED = ("0", "1/2", "3/4")
FIXED = Fraction(1, 4)


def schedule(base, count=8):
    envs = p.schedule(base, count)
    ids = []
    for env in envs:
        env["calibration"] = {k: env["net"] + j for j, k in enumerate(RATES, 80)}
        for item in env.values():
            ids.extend(item.values() if isinstance(item, dict) else (item,))
    if len(set(ids)) != len(ids) or not all(base <= k < base + 1000 for k in ids):
        raise ValueError("overlapping seeds")
    return envs


def calibration(seed, rate):
    """One past and one current observation from the same stable device."""
    g = f.rng(seed)
    old = 1 - 2 * torch.randint(2, (128,), generator=g)
    device = 1 - 2 * (torch.randint(16, (128,), generator=g) < 5).long()
    change = 1 - 2 * (torch.randint(4, (128,), generator=g) < rate).long()
    errors = 1 - 2 * (torch.randint(8, (128, 2), generator=g) == 0).long()
    h = old * device * errors[:, 0]
    n = old * change * device * errors[:, 1]
    return h * n


def estimate(x):
    c = Fraction(16 * int(x.sum()), 9 * len(x))
    return (1 - min(Fraction(1), max(Fraction(-1), c))) / 2


def priors(x, rate):
    if len(x) != 128:
        raise ValueError("expected 128 separate tools")
    return {
        "native": estimate(x),
        "small": estimate(x[:16]),
        "fixed": FIXED,
        "half": Fraction(1, 2),
        "oracle": Fraction(rate, 4),
    }


def evidence(state, history=None):
    """Joint likelihoods at F=+1 and F=-1 from signed counts or raw checks."""
    patterns = []
    masses = []
    for flip, current, a, j in product((1, -1), repeat=4):
        old = current * flip
        patterns.append((old * a, old * j, current * a, current * j, a, j))
        masses.append((11 if a > 0 else 5) * (15 if j > 0 else 1))
    signs = torch.tensor(patterns)
    if history is None:
        # With six observations, the signed dot is 2*matches - 6.
        dot = (state.flatten(1).long()[:, None] * signs[None]).sum(-1)
        matches = (dot + 6) // 2
    else:
        matches = (signs[:, history.device] == history.value).sum(-1).T
    return (7**matches * torch.tensor(masses)).reshape(-1, 2, 2, 4).sum(-1)


def posterior(lik, rate):
    if not 0 <= rate <= 1:
        raise ValueError("invalid transition probability")
    a, b1 = rate.numerator, rate.denominator
    weights = (b1 - a) * lik[:, 0] + a * lik[:, 1]
    return (weights[:, 0] - weights[:, 1]).to(D) / weights.sum(1).to(D)


class Features(NamedTuple):
    h1: torch.Tensor
    x: torch.Tensor
    s: torch.Tensor

    def batch(self, index):
        return Features(*(v[index] for v in self))


def initialize(env):
    init = b.initialize(env)
    return {k: init[k] for k in ("native", "uv", "input")}


def scores(stack, data, params):
    h = b.residual(data.h1, data.s, params["uv"])
    return {
        "native": d.linear(b.upper(stack, h)[1], params["native"]),
        "input": m.mixture(data.x, params["input"], data.s),
    }


def train(stack, env, training, validation):
    data, y = training
    check, target = validation
    if not len(y) or len(y) % d.BATCH:
        raise ValueError("incomplete batches")
    if any(v.requires_grad for net in stack.nets for v in net.w.values()):
        raise ValueError("frozen backbone required")
    params = initialize(env)
    adam = torch.optim.Adam(list(params.values()), lr=0.03)
    chosen, selected, losses = {}, {}, []
    for step in range(1, max(d.CHECKPOINTS) + 1):
        offset = (step - 1) * d.BATCH % len(y)
        ix = slice(offset, offset + d.BATCH)
        adam.zero_grad(set_to_none=True)
        logits = scores(stack, data.batch(ix), params)
        sum(d.loss(v, y[ix]) for v in logits.values()).backward()
        adam.step()
        if step in d.CHECKPOINTS:
            with torch.no_grad():
                logits = scores(stack, check, params)
                row = {k: float(d.loss(v, target)) for k, v in logits.items()}
                for name, value in row.items():
                    if not math.isfinite(value):
                        raise ArithmeticError("nonfinite validation loss")
                    if name not in chosen or value < chosen[name]["loss"]:
                        chosen[name] = {"step": step, "loss": value}
                        keys = ("native", "uv") if name == "native" else ("input",)
                        for k in keys:
                            selected[k] = params[k].detach().clone()
                losses.append({"step": step, "loss": row})
    return selected, {"chosen": chosen, "checkpoints": losses}


@torch.no_grad()
def commit(stack, data, history, rates, params):
    old = tuple(tuple(v.clone() for v in cache) for cache in stack.prev)
    clean = d.route(stack, data)
    uv, head = params["uv"], params["native"]
    state = p.scan(history)
    lik = evidence(state)
    separate = evidence(None, history)
    if not torch.equal(lik, separate) or not f.equal(
        p.direct(history), state.flatten(1)
    ):
        raise ArithmeticError("raw observations and recurrent counts disagree")

    def read(hidden, mean):
        s = data.report * mean
        trace = b.route(stack, clean, s, uv)
        score = d.linear(trace.h3, head)
        return m.Read(hidden, s, trace, score, f.sign(score))

    bits, diff = {}, {}
    for name, rate in rates.items():
        native = read(state, posterior(lik, rate))
        bits[name] = native.bit
        s = data.report * posterior(separate, rate)
        h = m.transform(clean.h1, s, uv)
        cache, h3 = b.upper(stack, h)
        expanded = d.Trace(clean.low, cache, h, h3)
        score = d.linear(h3, head)
        suffix = "" if name == "native" else "_" + name
        bits["direct" + suffix] = f.sign(score)
        bits["input" + suffix] = f.sign(m.mixture(data.x, params["input"], s))
        diff["score" + suffix] = o.error(native.score, score)
        if name == "native":
            main = native
            diff.update(d.changes(main.trace, expanded))
            diff["coefficient"] = o.error(main.s, s)
        if name == "fixed":
            uncalibrated = native
    bits["remove"] = f.sign(d.linear(clean.h3, head))
    bits["inverse"] = f.sign(d.linear(b.route(stack, clean, -main.s, uv).h3, head))

    def replay(hidden):
        return read(hidden, posterior(evidence(hidden), rates["native"]))

    # Withdraw calibration without changing any measurement, then reapply it.
    m.restored(uncalibrated, read(state, posterior(evidence(state), FIXED)))
    m.restored(main, replay(state))
    edited = replay(p.scan(history.edit()))
    m.restored(main, replay(p.scan(history.edit().edit())))
    m.restored(edited, replay(p.scan(history.edit().edit().edit())))
    local = state
    tag, sign = history.device[:, 0], history.value[:, 0]
    for expected in edited, main, edited:
        local = p.add(p.add(local, tag, -sign), tag, -sign)
        m.restored(expected, replay(local))
        sign = -sign
    d.check_clean(stack, data, clean)
    f.check(stack.prev, old)
    return bits, {
        "ordinary_preserved": len(main.bit),
        "restored": len(main.bit),
        "reapplied": len(main.bit),
        "incremental_restored": len(main.bit),
        "prior_restored": len(main.bit),
        "edited_bits": int((edited.bit != main.bit).sum()),
        "edited_scores": int((edited.score != main.score).sum()),
        "edited_matrix2": o.error(main.trace.middle.state, edited.trace.middle.state),
        "direct_error": diff,
        "write_effect": d.changes(main.trace, clean),
    }


def trial(env):
    stack = o.t.make(env["net"])
    basis = d.axes(env["axes"])

    def examples(split, n):
        sample = p.draw(env, basis, split, n)
        data = sample.world.visible
        with torch.no_grad():
            mean = posterior(evidence(p.scan(sample.history)), FIXED)
            if not f.equal(mean, p.posterior(sample.history)):
                raise ArithmeticError("fixed prior mismatch")
            feats = Features(d.route(stack, data).h1, data.x, data.report * mean)
        return feats, d.reveal(sample.world)[1]

    params, meta = train(stack, env, examples("train", 1024), examples("valid", 256))
    snapshot = {k: v.clone() for k, v in params.items()}
    tests = {}
    for name, rate in RATES.items():
        x = calibration(env["calibration"][name], rate)
        values = priors(x, rate)
        sample = p.draw(env, basis, name, 512)
        bits, checks = commit(
            stack, sample.world.visible, sample.history, values, params
        )
        tests[name] = {
            "groups": p.grade(sample, bits),
            "audit": checks,
            "p": {k: float(v) for k, v in values.items()},
            "p_exact": {k: str(v) for k, v in values.items()},
            "extra_checks": {k: {"native": 256, "small": 32}.get(k, 0) for k in values},
        }
        if not all(f.equal(value, params[k]) for k, value in snapshot.items()):
            raise ArithmeticError("test adaptation")
    return {"seeds": env, "training": meta, "tests": tests}


def pooled_group(tests):
    """Sum the three shifted trials before leaving one shared model out."""
    items = [tests[k]["groups"]["all"] for k in SHIFTED]
    return {
        "groups": {
            "all": {
                "rows": sum(r["rows"] for r in items),
                "arms": {
                    name: {
                        key: sum(r["arms"][name][key] for r in items) for key in values
                    }
                    for name, values in items[0]["arms"].items()
                },
            }
        }
    }


def study(envs):
    rows = [trial(env) for env in envs]
    tests = {}
    for rate in RATES:
        items = [r["tests"][rate] for r in rows]
        audit = d.audit(items)
        for key in ("incremental_restored", "prior_restored"):
            audit[key] = sum(r["audit"][key] for r in items)
        tests[rate] = {
            "groups": d.summary(items),
            "audit": audit,
            "extra_checks": {
                k: sum(r["extra_checks"][k] for r in items)
                for k in items[0]["extra_checks"]
            },
        }
    shifted = d.summary([pooled_group(r["tests"]) for r in rows])["all"]
    arms = shifted["arms"]
    return {
        "rows": rows,
        "tests": tests,
        "shifted": shifted,
        "shifted_passed": all(
            min(arms[k]["gap"], arms[k]["loo"]) > 0 for k in ("fixed", "half")
        ),
        "change_threshold": o.TOL,
        "note": "Native uses 128 calibration tools, small uses the first 16. Cost counts two replies per calibration tool shared by the corresponding residual, input and direct paths, not incremental between these paths. Six checks per test tool are common. Oracle receives the true transition probability for free. Half removes the temporal link but past reports can still inform shared device polarities. Positive gaps and leave-one-environment-out minima favor native. Arms share tools and calibration. Shifted pools the three changed rates within each environment before omission.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2807001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
