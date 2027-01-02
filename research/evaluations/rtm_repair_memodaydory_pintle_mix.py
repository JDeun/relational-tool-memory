"""PINTLE. Infer a convention per mode, edit two pooled positions and replay."""

from collections import defaultdict
from copy import deepcopy

import numpy as np
import rtm_repair_memodaydory_gaff_ops as op
import rtm_repair_memodaydory_pintle_policy as policy
import torch


def same(x, y):
    return (
        x.shape == y.shape
        and x.dtype == y.dtype
        and x.numpy().tobytes() == y.numpy().tobytes()
    )


def write(x, values, role, w, kind):
    base = op.start(x.repeat_interleave(2, dim=0))
    v, slope, c = policy.separate(values, role)
    if kind == "body":
        return base, base
    if kind == "ignore":
        slope = torch.ones_like(v)
    if kind == "reversed":
        before = op.State(op.move(base.value, v, w.body), base.length)
        first = op.apply(before, c, w)
        score = (first.value @ w.body).clamp(-1, 1) * slope
        return first, op.State(op.move(first.value, score, w.body), first.length)
    if kind not in ("internal", "early", "deep", "ignore"):
        raise ValueError("Unknown intervention")
    first = op.State(op.move(base.value, v * slope, w.body), base.length)
    return first, op.apply(first, c, w)


def transmit(net, z):
    return torch.cat(
        [
            net.layer(net.layer(x, 1), 2).flatten(1)
            for x in z.positions().float().split(64)
        ]
    )


def following(ids):
    by_prefix = defaultdict(list)
    shift = np.arange(len(ids))
    for i, (body, n, _) in enumerate(ids):
        by_prefix[body, n].append(i)
    for group in by_prefix.values():
        if len(group) != 4 or len(set(ids[group, 2])) != 4:
            raise ValueError("Need four distinct corrections")
        shift[group] = group[1:] + group[:1]
    return shift


def correction_replay(x, z, r, w, ids):
    shift = following(ids)
    prefix, original = write(x, z, r, w, "internal")
    updated = z.clone()
    updated[:, 2:] = z[shift, 2:]
    _, _, c = policy.separate(updated, r)
    reused = op.apply(prefix, c, w)
    _, full = write(x, updated, r, w, "internal")
    _, _, old = policy.separate(z, r)
    return {
        "correctionReplay": same(reused.positions(), full.positions()),
        "correctionUndo": same(
            original.positions(), op.apply(prefix, old, w).positions()
        ),
        "correctionMoved": not same(original.positions(), reused.positions()),
    }


def revised(h):
    history = deepcopy(h)
    for name in ("events", "refs"):
        history[name][0][0] = deepcopy(history[name][0][1])
    return history


@torch.no_grad()
def capture(checkpoint, prompts, histories, train):
    from rtm_repair_memodaydory_pintle_read import extract

    torch.use_deterministic_algorithms(True)
    net, cache = extract(checkpoint, prompts, train)
    torch.set_num_threads(4)
    ids = cache["lookup"]
    train_ids, val_ids = [np.asarray(h["tools"], dtype=np.int64) for h in histories]
    info = np.concatenate([policy.memory(h)[h["tools"]] for h in histories])
    if info.shape != (512, 2, 3) or set(val_ids) != set(range(8)):
        raise ValueError("Unexpected tool assignment")
    roles = torch.from_numpy(info[:, :, 0].flatten())
    features = torch.from_numpy(cache["features"]).double()
    y = torch.tensor(train["parts"], dtype=torch.float64) * 2 - 1
    outputs, chosen, axis, audit = policy.fit_parts(features, ids, y, train_ids)
    bodies = features[1][ids[:, 0]]
    u = policy.unique(ids, range(256))[0]
    center = op.unit(bodies[u]).mean(0)
    scale = bodies[u].norm(dim=-1).mean()
    w = op.Weights(axis, audit["axis_1_1"], audit["axis_1_2"], center, scale)
    cache.update(
        info=info, chosen=chosen.numpy(), center=center.numpy(), scale=scale.numpy()
    )
    cache.update({k: a.numpy() for k, a in audit.items()})
    for name, data in (
        ("internal", chosen),
        ("early", outputs[1]),
        ("deep", outputs[2]),
    ):
        first, last = write(bodies, data, roles, w, name)
        if name == "internal":
            cache.update(
                prefix=first.positions().numpy(), written=last.positions().numpy()
            )
        cache[name] = transmit(net, last).numpy()
    x, z, r = bodies[256:], chosen[256:], roles[512:]
    for kind in ("ignore", "body", "reversed"):
        cache[kind] = transmit(net, write(x, z, r, w, kind)[1]).numpy()

    picked = audit["picked"][256:]
    requests = policy.requested(z, r, picked)
    all_deep = policy.requested(outputs[2][256:], r, torch.ones_like(picked))
    cache.update(requested=requests.numpy(), allDeep=all_deep.numpy())
    checks = correction_replay(x, z, r, w, ids[256:])
    affected = torch.from_numpy(
        ((val_ids[:, None] == 0) & (np.arange(2) == 0)).flatten()
    )

    def replay(h, modified):
        learned = policy.memory(h)[val_ids]
        moved = (learned[:, :, 0] != info[256:, :, 0]).flatten()
        if not np.array_equal(
            learned[:, :, 1:], info[256:, :, 1:]
        ) or not np.array_equal(moved, affected.numpy() & modified):
            raise ValueError("Intervention did not isolate a single relationship")
        role = torch.from_numpy(learned[:, :, 0].flatten())
        return transmit(net, write(x, z, role, w, "internal")[1])

    h = histories[1]
    old = torch.from_numpy(cache["internal"][512:])
    new = replay(revised(h), True)
    undo = replay(h, False)
    again = replay(revised(h), True)
    cache.update(
        edited=affected.numpy(),
        editNew=new.numpy(),
        editUndo=undo.numpy(),
        editAgain=again.numpy(),
    )
    checks.update(
        otherStates=same(old[~affected], new[~affected]),
        changedStates=not same(old[affected], new[affected]),
        restoredStates=same(old, undo),
        reappliedStates=same(new, again),
        fewerReads=bool(requests.sum() < all_deep.sum()),
    )
    return cache, checks
