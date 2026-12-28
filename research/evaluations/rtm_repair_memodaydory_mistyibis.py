"""Flip only the current interpretation, with matched or self-selected requests."""

import json

import numpy as np
import rtm_repair_memodaydory_bronzeknot as world
import torch
from rtm_repair_memodaydory_nightbuntingfinch import score

core, model, e, g, b, z, law = (
    world.core,
    world.model,
    world.e,
    world.g,
    world.b,
    world.z,
    world.law,
)
SEEDS = range(124701001, 124701005)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sys, D = e.live.prepare(seed, rng)
    net, rho, k, wires = sys[3:]
    par = world.train(sys, D, rng, rate)
    pre = core.setup(net)
    rows = []
    for path in world.paths():
        past, notes, blocks = world.draw(rng, wires, path, rate, False)
        initial = law.start(g.evidence(net, k, past, notes), par)
        st = [initial] * 12
        hits = np.zeros((2, 6, 3), int)
        gain = np.zeros((2, 6))
        changes = np.zeros((2, 6, 3), int)
        for dev, obs, ev, _, _, _ in blocks:
            view = core.prepare(pre, ev)
            like = g.evidence(net, k, ev, obs)
            for fixed in (0, 1):
                for col in range(6):
                    idx = 6 * fixed + col
                    p, h, _, _ = law.advance(st[idx], like, par)
                    cue = obs.copy()
                    if 0 < col < 5:
                        cue[:, col - 1] *= -1
                    tab = e.live.predict(law.mix(p, h), rho, cue, par, True)
                    if col == 5:
                        tab[:] = 1 / 16
                    chan = core.Channel(pre, view, tab)
                    j = ev.j if fixed else b.t.choose(ev, chan.score(dev.task, ev))
                    probs = world.forecast(pre, view, tab, ev, j)
                    rec = z.execute(dev, ev, j)
                    ix = np.arange(len(j)), rec.z.astype(int) + 1
                    u, r = probs.transpose(1, 0, 2)
                    gain[fixed, col] += (np.log(r[ix]) - np.log(u[ix])).sum()
                    count, good = score(dev, chan.update(rec))
                    hits[fixed, col] += count
                    if col == 0:
                        ref = j, good
                    changes[fixed, col] += [
                        int((j != ref[0]).sum()),
                        int((good & ~ref[1]).sum()),
                        int((~good & ref[1]).sum()),
                    ]
                    st[idx] = law.advance(st[idx], g.evidence(net, k, rec, obs), par)[2]
        assert np.all(changes[1, :, 0] == 0)
        assert np.array_equal(
            hits[:, :, 2] - hits[:, 0:1, 2], changes[:, :, 1] - changes[:, :, 2]
        )
        rows.append([hits.tolist(), gain.tolist(), changes.tolist()])
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, world.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
