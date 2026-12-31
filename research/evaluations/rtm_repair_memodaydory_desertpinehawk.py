"""Remove a hypothesis-independent likelihood multiplier for a fixed recheck."""

import json

import numpy as np
import rtm_repair_memodaydory_cloudwoodpiper as b
import rtm_repair_memodaydory_cobaltpondlark as a
from rtm_repair_memodaydory_starlingwoodlark import like

SEEDS = range(332501001, 332501009)


def replace(obs, ev):
    row, mask, pack = obs
    return (*row[:3], ev, *row[4:]), mask, (ev, *pack[1:])


def normalize(joint, base):
    J = joint[0][3]
    B = base[0][3]
    assert np.array_equal(joint[1], base[1]) and np.all(J[B == 0] == 0)
    ratio = np.divide(J, B, where=B > 0, out=np.zeros_like(J))
    c = float(ratio.max())
    assert 0 < c <= 1 + 1e-12 and ratio.min() >= 0
    U = J / c
    assert (U <= B + 1e-12).all()
    return replace(joint, U), c


class Audit:
    def __init__(self):
        self.raw = None

    def apply(self, obs, base):
        fixed, c = normalize(obs, base)
        if self.raw is None:
            self.raw = obs
            self.factor = c
        assert np.array_equal(
            fixed[0][3], normalize(replace(obs, obs[0][3] * 0.5), base)[0][0][3]
        )
        return fixed

    def track(self, ar, p, models, base, seq, t, control):
        diag = {}
        if t < 0:
            for e in seq:
                for key in a.READERS:
                    e[3]["raw_" + key] = e[3][key]
                e[3]["noinfo_raw"] = e[3]["memory"]
            return diag
        raw = a.readers(ar, p, models, False)
        null = a.readers(ar, p, models, False)["memory"]
        reference = a.readers(ar, p, models, False)["memory"]
        unscaled = a.readers(ar, p, models, False)["memory"]
        for j, e in enumerate(seq):
            obs = base[j]
            full = self.raw if j == t else obs
            if j == t:
                for g in raw.values():
                    x = g.p * like(full[0], full[1])[None]
                    y = g.p * like(e[0], e[1])[None]
                    assert abs(x / x.sum() - y / y.sum()).max() < 1e-10
                assert np.array_equal(full[2][2], e[2][2])
                for factor in (1.0, 0.5, 0.125):
                    synthetic = replace(obs, obs[0][3] * factor)
                    neutral, c = normalize(synthetic, obs)
                    assert np.array_equal(neutral[0][3], obs[0][3]) and c == factor
            for k, g in raw.items():
                e[3]["raw_" + k] = g.see(*full)
            e[3]["noinfo_raw"] = unscaled.see(*(synthetic if j == t else obs))
            x = reference.see(*obs)
            y = null.see(*(neutral if j == t else obs))
            assert np.array_equal(x, e[3]["skip_memory"])
            assert (
                a.snapshot(null, y, null.h) == a.snapshot(reference, x, reference.h)
                and null.gain == reference.gain
            )
            if j == t:
                diag = {
                    "multiplier": self.factor,
                    "gates": [
                        float(v)
                        for v in (
                            reference.gain,
                            unscaled.gain,
                            raw["memory"].gain,
                            control[t][0],
                        )
                    ],
                }
                assert abs(e[3]["raw_adjust"] - e[3]["adjust"]).max() < 1e-10
        return diag


def run(*args, **kw):
    audit = Audit()
    return b.run(*args, transform=audit.apply, observer=audit.track, **kw)


def study(seeds):
    return a.model.study(
        seeds,
        train=a.r.train,
        run=run,
        paths_fn=lambda: b.PATHS,
        cls=a.r.State,
        execute=a.r.forward,
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
