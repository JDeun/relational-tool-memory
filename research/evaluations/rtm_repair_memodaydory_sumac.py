"""SUMAC. Lock decision tables before generating any evaluation cases."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path

import rtm_repair_memodaydory_anise as a
import rtm_repair_memodaydory_fennel as f
import torch

PRIORS = (F(1, 4), F(3, 8), F(5, 8), F(3, 4))
DIRECT = (
    "fit",
    "passive",
    "unlinked",
    "all",
    "common",
    "reverse",
    "blind",
    "perfect",
    "flipped_marker",
)
EPS = 1e-12


def pick(vals):
    if not torch.isfinite(vals).all():
        raise ArithmeticError("invalid scores")
    near = vals >= vals.amax(-1, keepdim=True) - EPS
    return near.long().argmax(-1)


def neural_policy(ans, joint, end):
    stop = ans.softmax(-1)
    gain = joint.exp().amax(-1).sum(-1) - float(f.COST)
    best = pick(torch.cat([stop.amax(-1, keepdim=True), gain], 1))
    force = 1 + pick(gain)
    prior = joint.softmax(-1).reshape(-1, 12, 4)
    posterior = end.softmax(-1)
    gap = (prior - posterior).abs().sum(-1) / 2
    changed = pick(prior) != pick(posterior)
    return torch.cat(
        (best[:, None], force[:, None], pick(stop)[:, None], pick(posterior)), 1
    ).tolist(), {"changed": int(changed.sum()), "tv": gap.max().item()}


def predictions(stack, params, mode, q, exact=False, treatment="trained"):
    z = torch.tensor(f.HIST, dtype=a.DT)
    p = torch.full((len(z),), float(q), dtype=a.DT)
    ans, joint, _ = a.observe(stack, params, mode, z, p, exact, treatment)
    # Do not reuse a later readout in the action selector.
    inputs = (
        z.repeat_interleave(12, 0),
        p.repeat_interleave(12),
        torch.arange(6).repeat_interleave(2).repeat(len(z)),
        torch.arange(2).repeat(6 * len(z)),
    )
    later = a.forward(stack, params, mode, inputs, exact, treatment)[2].reshape(
        -1, 12, 4
    )
    return ans, joint, later


def symbolic(fit, q, mode):
    if mode not in DIRECT:
        raise ValueError("unknown direct policy")
    marker = {"blind": "blind", "perfect": "perfect", "flipped_marker": "reverse"}.get(
        mode, "learned"
    )
    kind = mode if mode in ("all", "unlinked", "common", "reverse") else "fit"
    law = f.rates(fit, kind)
    rows = f.grid(law, q, marker=marker, passive=mode == "passive")
    actions = (1, 3, 5) if mode == "passive" else range(1, 7)
    result = []
    for row in rows:
        m = row["mass"]
        force = max(actions, key=lambda j: max(m[2 * j - 1]) + max(m[2 * j]))
        chosen, *answers = row["policy"]
        result.append([chosen, force, *answers])
    return result


@torch.no_grad()
def lock(fit, model, q):
    if fit["seed"] != model["device"] or q in f.TRAIN:
        raise ValueError("wrong device or prior")
    stack = a.r.a.t.make(model["seed"])
    policies, checks = {}, {}
    for mode in a.MODES:
        params = [torch.tensor(t, dtype=a.DT) for t in model["models"][mode]["params"]]
        out = predictions(stack, params, mode, q)
        policies[mode], checks[mode] = neural_policy(*out)
        if mode != "split" and (checks[mode]["changed"] or checks[mode]["tv"] > 1e-9):
            raise ArithmeticError("inconsistent posterior")
        if mode in ("mid", "late"):
            name = mode + "_exact"
            plain = predictions(stack, params, mode, q, True)
            error = max(
                (u - v).abs().max().item() for u, v in zip(out, plain, strict=True)
            )
            policies[name], checks[name] = neural_policy(*plain)
            checks[name]["max_score_error"] = error
            if error > 1e-9 or policies[name] != policies[mode]:
                raise ArithmeticError("compression disagreement")
        if mode == "mid":
            for name in ("off", "invert", "forget"):
                policies[name], checks[name] = neural_policy(
                    *predictions(stack, params, mode, q, treatment=name)
                )
    for name in DIRECT:
        policies[name] = symbolic(fit, q, name)
    return {
        "q": str(q),
        "device": model["device"],
        "policies": policies,
        "checks": checks,
    }


if __name__ == "__main__":
    a.r.a.t.setup()
    fits, models = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    output = [
        lock(fit, net, q) for fit, net in zip(fits, models, strict=True) for q in PRIORS
    ]
    print(json.dumps(output, sort_keys=True, allow_nan=False))
