"""Share a single final output between an unchanged general logit and tool memory."""

import json

import numpy as np
import rtm_repair_memodaydory_rustedowl as j
import torch

c = j.c
SEEDS = range(82901001, 82901004)
MODES = ("project", "add", "replace", "linear", "deep")


def projection(head):
    h = head.reshape(-1)
    return h[:, None] * h[None, :] / h.square().sum()


def write(proj, pack, p, key):
    base, u, v = pack
    w = u @ p[0] + v @ p[1]
    if key == "project":
        return base + (w - w @ proj)
    if key == "replace":
        return base @ proj + (w - w @ proj)
    if key == "add":
        return base + w
    if key == "deep":
        return w.tanh()
    assert key == "linear"
    return w


def learn(proj, pack, target, init, batches, key):
    p = [v.clone().requires_grad_() for v in init]
    opt = torch.optim.Adam(p, lr=0.025)
    for ids in batches:
        opt.zero_grad(set_to_none=True)
        pred = write(proj, [v[ids] for v in pack], p, key) @ p[2]
        (pred - target[ids]).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [v.detach() for v in p]


def assess(rng, sys, proj, bank, dev):
    net, head, _, _ = sys
    full, goal, edited, x, y, q = j.features(sys, rng, dev)
    pack = full[3:]
    base, u, v = pack
    stored = {k: write(proj, pack, p, k) for k, p in bank.items()}
    table = {k: stored[k] @ p[2] for k, p in bank.items()}
    p = bank["project"]
    table["exact"] = goal
    # A direct comparator may also consume the shared general row.
    z = torch.cat((u, v), 1) @ torch.cat(p[:2], 0)
    table["external"] = (base + (z - z @ proj)) @ p[2]
    table["expanded"] = base @ p[2] + z @ (p[2] - proj @ p[2])
    for k, a, b in (
        ("remove", 0 * u, 0 * v),
        ("negative", -u, -v),
        ("swap", u.roll(1, 0), v.roll(1, 0)),
    ):
        table[k] = write(proj, (base, a, b), p, "project") @ p[2]
    original = j.core.v.b.forward(net, x) @ head

    def compare(row):
        pred = row @ head
        return [
            float((pred - original).abs().max()),
            int((pred.sign() != original.sign()).sum()),
            int((pred.sign() == y).sum()),
        ]

    general = {k: compare(stored[k]) for k in ("project", "add", "replace")}
    general["base"] = compare(base)
    corrected = write(proj, (base, u, edited), p, "project")
    restored = write(proj, pack, p, "project")
    assert torch.equal(stored["project"], restored)
    assert torch.equal(corrected, write(proj, (base, u, edited), p, "project"))
    assert (
        max(general[k][0] for k in ("project", "replace", "base")) < 1.0e-10
        and compare(corrected)[0] < 1.0e-10
    )
    errs = [
        float((table["project"] - table[k]).abs().max())
        for k in ("external", "expanded")
    ]
    assert max(errs) < 1.0e-10
    return {
        "scores": j.grade(dev, q, table),
        "general": general,
        "errors": errs,
        "edits": int(((corrected @ p[2]).sign() != table["project"].sign()).sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    sys, main = j.foundation(seed, rng)
    proj = projection(sys[1])
    full, target, p, batches = j.training(sys, rng)
    bank = {k: learn(proj, full[3:], target, p, batches, k) for k in MODES}
    env = [assess(rng, sys, proj, bank, c.draw(rng, 96, i)) for i in range(8)]
    return {"env": env, "held": j.core.check(sys[0], main)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
