"""Feedback after a tool answer, with and without a committed intervention."""

import json
from random import Random

import rtm_repair_memodaydory_greenwing as e
import rtm_repair_memodaydory_reedfinch as d
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_reedfinch import r
from rtm_repair_memodaydory_treemartin import comparison, sample

SEEDS = range(42701001, 42701003)


def attach(x, sign, echo):
    out = torch.cat((x[:, :7], torch.zeros_like(x[:, 7:]), x[:, 7:]), 1)
    out[:, 7, 3] = 2.0
    out[:, 7, 4] = sign
    out[:, 8, 6] = echo.to(r.D) * 4 - 2
    return out


def pretrain(g, net, w):
    x, truth = comparison(g, e.stream(g, 2048)[0])
    sign = r.coins(g, len(x)).to(r.D) * 2 - 1
    echo = r.coins(g, len(x)).bool()
    x = attach(x, sign, echo)
    truth = torch.where(echo, sign, truth)
    params = [
        v
        for k, v in net.w.items()
        if k.startswith(tuple(f"model.layers.{j}." for j in range(3)))
    ] + [w]
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.015)
    for _ in range(240):
        ids = torch.randint(len(x), (64,), generator=g)
        opt.zero_grad(set_to_none=True)
        scores = net.layer(e.hidden(net, x[ids]), 2)[:, -1] @ w
        loss = F.softplus(-scores * truth[ids]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in params:
        v.requires_grad_(False)


def sign(z):
    return (z > 0).to(r.D) * 2 - 1


def experiment(seed):
    rng = Random(seed)
    g, _, net, head = r.init(seed)
    pretrain(g, net, head)
    tables = e.calibration(rng)
    w, h = e.fit(g, net, sample(g, rng, tables, e.TRAIN, 128))
    test = sample(g, rng, tables, range(8), 96)
    x = test["x"]
    mid = e.hidden(net, x[:, :7])
    prior = d.common(net, mid, 6)
    shift = test["f"] @ w
    scores = {"posterior": test["direct"]}
    carry = {}
    for key, factor in (("native", 0), ("read", 1), ("commit", 1), ("reverse", -1)):
        out, state = d.step(net, mid[:, 6] + factor * shift, prior, key == "read")
        scores[key] = out @ h
        carry[key] = state
    assert torch.equal(sign(scores["read"]), sign(scores["commit"]))
    # All arms except commit advance using the unmodified input.
    rows = {}
    log = {}
    for key, v in scores.items():
        pred = sign(v)
        cnt = {}
        for echo in (False, True):
            z = attach(x, pred, torch.full_like(pred, echo))
            values = e.hidden(net, z)
            state = carry["commit" if key == "commit" else "native"]
            for t in (7, 8):
                y, state = d.step(net, values[:, t], state)
            output = y @ head
            if key == "read":
                baseline = net.layer(values, 2)[:, -1] @ head
                cnt["err_" + str(echo)] = float((baseline - output).abs().max())
                assert cnt["err_" + str(echo)] < 1e-10 and torch.equal(
                    sign(baseline), sign(output)
                )
            label = pred if echo else test["y"]
            cnt["echo" if echo else "ordinary"] = int((sign(output) == label).sum())
            if echo:
                cnt["truth"] = int((sign(output) == test["t"]).sum())
            log[key, echo] = sign(output)
        rows[key] = cnt
    change = sign(scores["read"]) != sign(scores["native"])
    follow = change
    for mode in ("native", "read"):
        follow = follow & (log[mode, True] == sign(scores[mode]))
    diff = log["native", False] != log["read", False]
    assert not (diff & ~change).any()
    affected = e.delta(log["read", False], log["native", False], test["y"])
    contam = e.delta(log["commit", False], log["read", False], test["y"])
    return {
        "seed": seed,
        "qualified": min(rows["native"][k] for k in ("ordinary", "echo"))
        >= 0.75 * len(x),
        "tool": e.metrics(scores, test["t"], test["e"]),
        "rows": rows,
        "changed": int(change.sum()),
        "ordinary": int(diff.sum()),
        "follow": int(follow.sum()),
        "effects": affected,
        "stored": contam,
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
