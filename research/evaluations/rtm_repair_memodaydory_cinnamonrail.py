"""Frozen disagreement-only policy, fresh training and delayed transcription repair."""

import json

import numpy as np
import rtm_repair_memodaydory_bronzeprion as b
import rtm_repair_memodaydory_windmartin as historic
import torch

f, d, w = b.f, b.d, b.w
SEEDS = range(68901001, 68901009)
BASE = "gate_split"
CONTROLS = ("pair", "gate_mlp", "gate_recurrent")


def plan(system, o):
    m, _, base, bank = system
    p, l = d.decode(m, o)
    x, q = f.s.features(o, p, l)
    pack = f.tensor(o, x)
    params = bank["split"]
    r = f.f.recurrent(pack[0], params)
    hidden = f.f.hidden(base, pack, params, "split")
    change = f.delta(base, pack, params, "split").numpy()
    j = d.plans(p, l)
    pick = np.where(
        j["fact"] != j["direct"],
        d.choose(np.column_stack((q[:, 0], q[:, 1] + change))),
        j["pair"],
    )
    state = (o.events.tobytes(), q.tobytes(), change.tobytes(), pick.tobytes()) + tuple(
        t.numpy().tobytes() for t in (*pack, r, hidden)
    )
    return pick, p["avg"], l, state


def corrections(system, rng, e):
    o, z = w.panel(rng, e, 32)
    seq = o.events.copy()
    seq[:, 0, 2] ^= 1
    edited = o._replace(events=seq)
    a = plan(system, edited)[0]
    y = w.probe(edited, z, a)

    def snapshot(obs):
        pick, j, l, bits = plan(system, obs)
        guess = d.predict(j, l, a, y)[0]
        return bits + (guess.tobytes(),), pick, guess[:, 2]

    old, original, u = snapshot(edited)
    assert np.array_equal(a, original)
    seq[:, 0, 2] ^= 1
    new, revised, v = snapshot(edited)
    assert new == snapshot(o)[0]
    seq[:, 0, 2] ^= 1
    assert old == snapshot(edited)[0]
    seq[:, 0, 2] ^= 1
    assert new == snapshot(edited)[0]
    truth = w.fire(o, z) @ np.array([2, 1])
    return [
        int(x.sum())
        for x in (
            a != revised,
            u != v,
            (u != truth) & (v == truth),
            (u == truth) & (v != truth),
        )
    ]


def trial(seed):
    rng = np.random.default_rng(seed)
    system, other, general = b.fit(rng, seed, ("split", "recurrent", "mlp"))
    env = []
    for e in range(4):
        o, z = w.panel(rng, e, 512)
        p, l = d.decode(system[0], o)
        a, _ = b.policies(system, other, o, p, l)
        assert np.array_equal(a[BASE], plan(system, o)[0])
        env.append(d.score(o, z, a, d.observe(o, z, p, l, a), base=BASE))
    return {
        "general": general,
        "env": env,
        "repair": [corrections(system, rng, e) for e in range(4)],
    }


def summarize(rows):
    def count(s, k, omit=-1):
        return np.sum([v[k][:3] for i, v in enumerate(s["env"]) if i != omit], 0)

    tests = {
        k: historic.signs([int(count(s, BASE)[2] - count(s, k)[2]) for s in rows])
        for k in CONTROLS
    }
    strict = []
    for omit in range(-1, 4):
        total = {
            k: np.sum([count(s, k, omit) for s in rows], 0) for k in rows[0]["env"][0]
        }
        strict.append(
            all(np.all(total[BASE] > v) for k, v in total.items() if k != BASE)
        )
    return {
        "rows": rows,
        "tests": tests,
        "strict": strict,
        "passed": all(strict) and all(v[-1] for v in tests.values()),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return summarize([trial(n) for n in seeds])


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
