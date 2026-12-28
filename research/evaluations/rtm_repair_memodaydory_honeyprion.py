"""One corrected incident. Rebuild only the affected slot suffix and retain the real probe."""

import json

import numpy as np
import rtm_repair_memodaydory_harborkite as t
import torch

s, r, w, d = t.s, t.r, t.w, t.d
SEEDS = range(70301001, 70301003)
MODES = ("first", "second", "direct")


def delayed(b, rows, pos, kind):
    old = b.ledger
    ledger = s.Ledger(*(a.copy() for a in old))
    if kind == "late":
        rows = rows[old.mask[rows, pos]]
        ledger.mask[rows, pos] = False
        ledger.confirmed[rows, pos] = -1
    elif kind == "error":
        ledger.reading[rows, pos] ^= 1
    else:
        raise ValueError(kind)
    return b._replace(ledger=ledger), rows


def patch(base, old, inputs, rows, pos, p, mode):
    h = old.clone()
    start = old[rows, pos - 1] if pos else None
    if len(rows):
        h[rows, pos:] = t.states(base, inputs[rows, pos:], p, mode, start=start)
    return h


def forecast(m, query, h, sign, ref, p, action=None, reading=None):
    logits = t.logits(h[:, -1], sign, ref, p)
    priors = torch.softmax(logits, 1).numpy()
    plans, link = r.plan(m, query, {"k": priors})
    pick, j = plans["k"]
    if action is None:
        return pick
    raw = j[np.arange(len(pick)), action, reading]
    cond = raw / raw.sum(1, keepdims=True)
    prob = d.h.blend(link, cond)
    guess, cause = d.predict(j, link, action, reading)
    return (h.numpy(), logits.numpy(), prob), (pick, guess, cause)


def check(a, b, idx):
    exact = True
    for v, u in zip(a[0], b[0], strict=True):
        assert np.allclose(v[idx], u[idx], atol=1.0e-10, rtol=0)
        exact &= v[idx].tobytes() == u[idx].tobytes()
    for v, u in zip(a[1], b[1], strict=True):
        assert np.array_equal(v[idx], u[idx])
    return exact


def audit(system, b, z, edited, rows, pos, mode):
    m, coeff, base, bank = system
    p = bank[mode]
    x, sign, ref = t.pack(s.inputs(m, edited), coeff)
    y = t.vec(s.encode(b.ledger))
    q = b.query
    before = t.states(base, x, p, mode)
    action = forecast(m, q, before, sign, ref, p)
    reading = w.probe(q, z, action)

    def snapshot(h):
        return forecast(m, q, h, sign, ref, p, action, reading)

    initial = snapshot(before)
    updated = snapshot(t.states(base, y, p, mode))
    same = np.ones(len(action), bool)
    same[rows] = False
    assert check(initial, updated, same)
    assert torch.equal(before[:, :pos], torch.as_tensor(updated[0][0][:, :pos]))
    h = before
    exact = 0
    for data, expected in ((y, updated), (x, initial), (y, updated)):
        h = patch(base, h, data, rows, pos, p, mode)
        actual = snapshot(h)
        assert check(initial, actual, same)
        exact += int(check(expected, actual, slice(None)))
    new, v, _ = actual[1]
    u = initial[1][1]
    truth = w.fire(q, z) @ r.KEY
    good = u[:, 2] == truth
    hit = v[:, 2] == truth
    stats = [action != new, u[:, 2] != v[:, 2], hit & ~good, good & ~hit]
    return [
        len(rows),
        len(rows) * (4 - pos),
        exact,
        *[int(f[rows].sum()) for f in stats],
    ]


def trial(seed):
    rng = np.random.default_rng(seed)
    system, gen = t.fit(rng, seed, MODES)
    env = []
    for i in range(5):
        b, z = s.batch(rng, 128, i)
        rows = 4 * np.arange(128) + rng.integers(4, size=128)
        pos = (i + seed) % 4
        out = {}
        for k in ("error", "late"):
            edited, which = delayed(b, rows, pos, k)
            out[k] = {
                name: audit(system, b, z, edited, which, pos, name) for name in MODES
            }
        env.append(out)
    return {"env": env, "general": gen}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
