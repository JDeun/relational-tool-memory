"""Integrate out the future observation and both targets for each old device."""

import json
from random import Random

import numpy as np
import rtm_repair_memodaydory_willowgrouse as w

SEEDS = range(46101001, 46101004)
LAWS = {
    "reverse": w.REVERSE,
    "same": w.SAME,
    "cycle": w.CYCLE,
    "independent": w.UNIFORM,
}
PAIR = np.array(w.r.f.PAIRS)


def transfer(old, law):
    return w.unit(old @ law)


def predictions(prior):
    joint = w.channel()[1]
    v = np.einsum("ik,okp->iop", prior, joint)
    f = ((v[..., 2] + v[..., 3]) > (v[..., 0] + v[..., 1])).astype(int)
    s = ((v[..., 1] + v[..., 3]) > (v[..., 0] + v[..., 2])).astype(int)
    return 2 * f + s, v.argmax(-1)


def scores(prior, ref):
    joint = w.channel()[1]
    individual, pair = predictions(prior)
    correct = (PAIR[:, :, None] == PAIR.T[None, :, :]).mean(1)
    weights = correct[individual]
    correct[ref]

    def marginal(values):
        return values.mean(0)

    use = [
        marginal(weights),
        marginal(np.eye(4)[individual]),
        marginal(np.eye(4)[pair]),
    ]
    # For each bit, count gained and lost mass separately.
    for change in (1, -1):
        diff = 0.0
        for i in (0, 1):
            diff = diff + 0.5 * (
                change
                * (
                    (PAIR[individual, i][..., None] == PAIR[:, i]).astype(int)
                    - (PAIR[ref, i][..., None] == PAIR[:, i]).astype(int)
                )
                > 0
            )
        use.append(marginal(diff))
    return np.einsum("mop,okp->km", np.array(use), joint)


def trial(seed):
    rng = Random(seed)
    laws = w.learn(rng)
    laws.update(
        trust=w.SAME,
        blend=(laws["em"] + w.UNIFORM) / 2,
        **{"oracle_" + k: v for k, v in LAWS.items()},
    )
    by = {key: [] for key in laws}
    for i in w.K:
        old = w.evidence(w.logs(rng, [i] * 64, 64))
        ref = predictions(transfer(old, w.UNIFORM))[0]
        for key, law in laws.items():
            by[key].append(scores(transfer(old, law), ref))
    out = {}
    for env, law in LAWS.items():
        arms = {
            k: np.einsum("ij,ijm->m", law, np.array(rows)) for k, rows in by.items()
        }
        base = arms["uniform"]
        for v in arms.values():
            assert abs(v[0] - base[0] - v[3] + v[4]) < 1.0e-10
        out[env] = {
            k: v.tolist() for k, v in arms.items() if not k.startswith("oracle_")
        }
        out[env]["oracle"] = arms["oracle_" + env].tolist()
    deleted = {
        k: [
            sum(out[e][k][0] - out[e]["uniform"][0] for e in LAWS if e != held) / 3
            for held in LAWS
        ]
        for k in laws
        if not k.startswith("oracle_")
    }
    return {"seed": seed, "env": out, "deleted": deleted}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, sort_keys=True))
