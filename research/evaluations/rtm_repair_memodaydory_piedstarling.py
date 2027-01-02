"""Transport separately learned evidence along three reserved residual coordinates."""

import json

import numpy as np
import rtm_repair_memodaydory_dusksparrow as d
import rtm_repair_memodaydory_willowfinch as w
import torch
from rtm_repair_memodaydory_eartheagle import STEPS, b, c, setup, vec

SEEDS = range(50301001, 50301003)


def mixture(belief):
    return np.einsum("k,kij->ij", belief, np.eye(3)[w.PERM])


def write(post, mix):
    return vec(((2 * post - 1)[:, None, :] * mix[None, :, :]).reshape(-1, 3))


def replace(x, s):
    return torch.cat((x[:, :-1], torch.cat((x[:, -1, :5], s), 1)[:, None, :]), 1)


def carry(net, x, s, mode="shared"):
    state = replace(net.layer(x, 0), s)
    scale = torch.ones_like(s)
    for j in (1, 2):
        evidence = state[:, -1, -3:]
        state = net.layer(state, j)
        if mode == "free":
            continue
        gain = 1 + 0.25 * torch.tanh(state[:, -1, :3])
        if mode == "shared":
            gain = gain.mean(1, keepdim=True)
        state = replace(state, evidence * gain)
        scale = scale * gain
    return state, scale


def read(state):
    return (state[:, -1, -3:].sum(1) > 0).numpy().reshape(64, 3)


def trial_env(rng, net, x, law):
    ix, post, data = w.prepare(rng, law, 12)
    series, ledger, spoken = w.intervene_all(post, *data, True)
    belief = series[-1]
    s = write(post, mixture(belief))
    mass = w.r.joint(law).sum(2)[:, w.PERM[ix]]
    soft = w.predict(post, belief)
    ref = soft > 0.5
    initial, gain = carry(net, x, s)
    recovered = ((initial[:, -1, -3:] / gain).sum(1).numpy().reshape(64, 3) + 1) / 2
    assert np.allclose(recovered, soft, atol=1.0e-12, rtol=0)
    assert np.array_equal(np.abs(recovered - 0.5) <= 0.25, np.abs(soft - 0.5) <= 0.25)
    preds = {
        "direct": ref,
        "shared": read(initial),
        "individual": read(carry(net, x, s, "individual")[0]),
        "free": read(carry(net, x, s, "free")[0]),
        "off": read(carry(net, x, 0 * s)[0]),
        "neg": read(carry(net, x, -s)[0]),
        "unmapped": read(carry(net, x, write(post, np.ones((3, 3)) / 3))[0]),
        "best": post[:, w.PERM[np.argmax(belief)]] > 0.5,
        "paired": w.r.choose(soft, True),
    }
    log = tuple(zip(ledger, spoken, strict=True))
    answers = read(initial)
    changes = []
    for j, (row, a, y) in enumerate(ledger):
        records = ledger[:j] + ((row, a, 1 - y),) + ledger[j + 1 :]

        def restore(events):
            new = w.update(post, events)
            replacement = write(post, mixture(new))
            return carry(net, x, replacement)[0], w.predict(post, new)

        new, p = restore(records)
        undone, _ = restore(ledger)
        again, _ = restore(records)
        assert torch.equal(initial, undone) and torch.equal(new, again)
        assert np.array_equal(read(undone), answers) and np.array_equal(
            read(new), read(again)
        )
        assert np.array_equal(read(new), p > 0.5)
        assert tuple(zip(ledger, spoken, strict=True)) == log
        changes.append(
            [
                int((answers != read(new)).sum()),
                int((initial != new).any(2).any(1).sum()),
            ]
        )
    return {
        "arms": {k: d.assess(mass, v, ref) for k, v in preds.items()},
        "changes": changes,
        "disagreements": int((answers != ref).sum()),
        "max_error": float(np.max(np.abs(recovered - soft))),
        "margin": float(np.min(abs(soft - 0.5))),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    idx = torch.randint(
        2048, (STEPS, 64), generator=torch.Generator().manual_seed(seed + 6000)
    )
    net, head, _, _ = setup(seed, idx, c.general(rng, 2048))
    x, y = c.general(rng, 1024)
    base = b.forward(net, x) @ head
    env = [trial_env(rng, net, d.inputs(), law) for law in w.LAWS]
    assert torch.equal(base, b.forward(net, x) @ head)
    return {"seed": seed, "env": env, "general": int((torch.sign(base) == y).sum())}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
