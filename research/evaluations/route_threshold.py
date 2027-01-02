"""Fresh fixed-cutoff study, separate from all batch ranking trials."""

import json
import sys

import numpy as np
import route_bayes as bayes
import torch
from route_lab import Delivery, make
from route_memory import tensors, train
from route_packing import groups
from route_policy import plan
from route_trial import finish, primary

START = {"c": 484501001, "d": 484601001}


@torch.inference_mode()
def first(net, data):
    x = tensors(data)
    info = net.write(*x[:2])
    h, p = net.block(x[0].new_zeros(len(x[0]), 64, 12), info, "inside")
    p = p.softmax(-1)
    return h, p, net.rank(net.features(h, p, *x[2:])), info


@torch.inference_mode()
def sparse(net, data, cutoff, control=None):
    sizes = []
    hook = net.block.register_forward_pre_hook(
        lambda mod, args: sizes.append(len(args[0]))
    )
    try:
        h, p, rank, info = first(net, data)
        keep = (
            rank > cutoff
            if control is None
            else torch.as_tensor(control, dtype=torch.bool)
        )
        active = keep.nonzero().ravel()
        if active.numel():
            part = tuple(x.index_select(0, active) for x in info)
            h = h.index_select(0, active)
            for _ in range(2):
                h, score = net.block(h, part, "inside")
            p.index_copy_(0, active, score.softmax(-1))
    finally:
        hook.remove()
    depth = 1 + 2 * keep.long()
    assert sum(sizes) == int(depth.sum())
    return p.numpy(), depth.numpy(), rank.numpy(), sizes


def apply(net, env, cutoff, control=None):
    data = env.public()
    p, d, r, sizes = sparse(net, data, cutoff, control)
    a, counts = plan(p, *data[2:], return_counts=True)
    return {
        "p": p.tolist(),
        "rank": r.tolist(),
        "depth": d.tolist(),
        "block": sizes,
        "enumerated": counts.tolist(),
        "own": finish("inside", env, data, p, a),
    }


def run(tag):
    seed = START[tag]
    train_env = make(seed, train=True)
    f = train_env.public()
    params = {
        k: bayes.fit(*f[:2], train_env.current, k == "mixture").tolist()
        for k in ("single", "mixture")
    }
    net, record = train(seed + 1, f, train_env.current, "inside")
    del f, train_env
    calibration = make(seed + 4, train=True)
    public = calibration.public()
    scores = np.concatenate(
        [
            first(net, [x[j : j + 64] for x in public])[2].numpy()
            for j in range(0, 2048, 64)
        ]
    )
    del calibration, public
    cutoff = float(np.median(scores))
    env = make(seed + 2)
    adaptive = apply(net, env, cutoff)
    more = int(np.count_nonzero(np.asarray(adaptive["depth"]) == 3))
    random = np.random.default_rng(seed + 3).permutation(len(env.group)) < more
    models = {
        "fixed_cutoff": adaptive,
        "matched_random": apply(net, env, cutoff, random),
    }
    for name in ("one", "two", "three", "inside", "single", "mixture"):
        models[name] = primary(name, env, params, {"inside": net}, None)
    reorder = []
    for order in groups(adaptive["rank"]):
        e = Delivery(**{k: v[order] for k, v in vars(env).items()})
        reorder.append({"index": order.tolist(), "paths": apply(net, e, cutoff)})
    rows = np.arange(0, len(env.current), 64)
    edit = env.edit(rows)
    altered = apply(net, edit, cutoff)
    restore = edit.edit(rows)
    assert adaptive == apply(net, restore, cutoff)
    assert altered == apply(net, restore.edit(rows), cutoff)
    return {
        "seed": seed,
        "training": record,
        "direct": params,
        "calibration": scores.tolist(),
        "cutoff": cutoff,
        "env": env.dump(),
        "models": models,
        "orders": reorder,
        "changed": altered,
        "restored": True,
        "answers": env.deliver().tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            run(sys.argv[1]), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
