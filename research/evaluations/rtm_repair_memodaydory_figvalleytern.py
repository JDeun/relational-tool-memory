"""Separate evidence from the two regular calls and from the single optional check."""

import json

import rtm_repair_memodaydory_cloudgateibis as b
import torch

SEEDS = range(344501001, 344501009)


def split(score, state, obs, baseline, U, V, **kw):
    W = (state * baseline[:, None]).sum((-2, -1))
    changed = (obs != baseline).flatten(1).any(1)
    ordinary = b.change(U, W)
    live = torch.where(changed[:, None, None], b.change(W, V), 0.0)
    supported = (U > 0) & (V > 0) & (W > 0)
    err = (score * (1 + ordinary * live) - ordinary - live).abs()
    assert torch.where(supported, err, 0.0).max() < 1.0e-10
    return ordinary, live


def evidence(f, score, alpha, effect, **kw):
    _, live = split(score, **kw)
    return b.transition(f, live, alpha, effect)


def regular(f, score, alpha, effect, **kw):
    ordinary, _ = split(score, **kw)
    return b.transition(f, ordinary, alpha, effect)


def study(seeds):
    records = {}

    def train(data, core, kind, op):
        if kind == "pair":
            records["ordinary"] = b.choose(data, core, kind, regular)
            records["combined"] = b.choose(data, core, kind, b.transition)
        return b.choose(data, core, kind, op)

    def controls(probs, data, models, chosen):
        core = models["adjust"]
        for key, op in (("ordinary", regular), ("combined", b.transition)):
            probs[key + "_fit"] = b.forward(data, core, "pair", records[key][0], op=op)
            probs[key + "_same"] = b.forward(data, core, "pair", chosen["pair"], op=op)
        for key, alpha in (("plus", 4), ("minus", -4)):
            probs[key] = b.forward(data, core, "pair", alpha, op=evidence)
        active = (data[3] != data[7]).flatten(2).any(2)
        assert active.sum(1).max() <= 1
        before = (active.cumsum(1) - active.long()) == 0
        for key in ("memory", "negative", "swap", "plus", "minus"):
            b.agree(probs[key][before], probs["pair_off"][before])
        records["changed"] = active.tolist()

    result = b.study(seeds, evidence, controls, train)
    for (pivot, _), changes in zip(
        result["histories"], records["changed"], strict=True
    ):
        assert all(not flag or idx == pivot for idx, flag in enumerate(changes))
    result["separated"] = records
    return result


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
