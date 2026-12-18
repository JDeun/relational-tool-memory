"""R1837. Maximal Brier gain when any one record may be verified."""

import json
import sys

import numpy as np
import rtm_trust_analog_learn_bound as fixed
import rtm_trust_analog_locations as trial
import torch

mem, learn = trial.mem, trial.learn
REF = "885450237f3e9b4ab5d59a1e11abb901b5b5e36b684817930603b66fe5b94b14"


def envelope(m, u, e, y, before, options):
    assert options.shape == (7, *before.shape)
    # Union of intersecting intervals. A single optimal query suffices.
    lower = np.minimum(options.min(0), before)
    upper = np.maximum(options.max(0), before)
    best = fixed.bound(m, u, e, y, lower, upper)["joint"]
    individual = np.stack(
        [fixed.bound(m, u, e, y, before, h)["joint"] for h in options]
    )
    np.testing.assert_allclose(best, individual.max(0), rtol=0, atol=1e-14)
    return best, individual


def evaluate(lock):
    path = mem.data.root / "rtm-autoresearch-1835-selective.json"
    sha = mem.data.seal.sha
    assert (
        sha(path) == REF
        and sha(trial.PATH) == lock
        and sha(learn.PATH) == trial.LOCK
        and sha(mem.PATH) == learn.exp.LOCK
    )
    ref = json.loads(path.read_text())["panels"]
    panels = {t: {} for t in ref}
    rows, train_y = mem.inputs()
    with (
        np.load(learn.PATH, allow_pickle=False) as old,
        np.load(trial.PATH, allow_pickle=False) as new,
        np.load(mem.PATH, allow_pickle=False) as bank,
    ):
        assert str(new["source"]) == trial.LOCK
        np.testing.assert_array_equal(new["ordinary"], [6, 248320, 0])
        for key, _, _, y, valid, _ in fixed.grade.grade.prior.pools():
            pair = rows[key]
            _, _, choice = learn.inputs(
                pair,
                rows["train"],
                train_y,
                bank[key + "Index"],
                bank[key + "Distance"],
            )
            assert (
                new[key + "Errors"].shape == (7, 2) and new[key + "Errors"].max() < 1e-8
            )
            s = new[key]
            base = old[key][0]
            np.testing.assert_array_equal(
                np.take_along_axis(s, choice[None], axis=0)[0], base[1]
            )
            for i in range(7):
                np.testing.assert_array_equal(s[i, i + 1], s[0, 1])
            for e in mem.proj.RATES:
                m, u, _, cap = mem.proj.components(*pair, e)
                before, after = learn.study.policy.strengths(base, cap)
                args = m.ravel(), u.reshape(2, -1), e, y.ravel(), before
                original = fixed.bound(*args, after)["joint"]
                best, individual = envelope(*args, learn.study.policy.strengths(s, cap))
                np.testing.assert_allclose(
                    original,
                    np.take_along_axis(individual, choice[None], 0)[0],
                    atol=1e-14,
                    rtol=0,
                )
                assert (best - original).min() >= -1e-14
                for tag, pi in (("mixture", 0.5), ("clean", 1.0), ("corrupted", 0.0)):
                    a, b = (fixed.score.aggregate(x, pi) for x in (original, best))
                    for i, phase in enumerate(("usual", "shifted")):
                        name = key + "_" + phase
                        panel = panels[tag].setdefault(name, {}).setdefault(str(e), {})
                        active = np.arange(256) // 128 == i
                        for label, mask in (("matched", valid), ("mismatch", ~valid)):
                            use = active & mask
                            assert use.sum() == 64
                            prev = ref[tag][name][str(e)][label]["internal"]["joint"]
                            assert abs(prev - a[use].mean()) < 1e-12
                            panel[label] = {
                                "fixed": prev,
                                "free": float(b[use].mean()),
                                "increase": float((b - a)[use].mean()),
                            }
    return {
        "run": 1837,
        "source": lock,
        "reference": REF,
        "oracle": True,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
