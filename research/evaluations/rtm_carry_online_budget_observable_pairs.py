"""R5324. Which of the observable splits can be removed in hindsight?"""

import json

import numpy as np
import rtm_carry_online_budget_observable_limit as trial

REG = "a6d20881b6224799528fc6685c0127958a52bd71"
LOCK = "3fffdb7e00743d386ec36fd5adace11007b51d7def3e850d9032f7417979753a"
MASKS = {"ageDuration": 6, "ageOrder": 5, "durationOrder": 3}
limit = trial.prior


def combine(x, mask):
    if mask not in MASKS.values() or x.shape[-2:] != (2, 576):
        raise ValueError("Expected two registered bits and 576 cells")
    groups = np.arange(8) & mask
    data = x.reshape(*x.shape[:-1], 72, 8)
    return np.stack(
        [data[..., groups == v].sum(-1) for v in np.unique(groups)], axis=-1
    ).reshape(*x.shape[:-1], 288)


def report(path=trial.f.ROOT / "rtm-autoresearch-5322-observable-limit.json"):
    assert trial.f.pred.sha(path) == LOCK
    frozen = json.loads(path.read_text())
    assert frozen["bits"] == trial.BITS
    prior = []
    for suffix, lock in (
        ("5315-change-factor", limit.LOCK),
        ("5314-change-trust", trial.factor.LOCK),
    ):
        p = trial.f.ROOT / f"rtm-autoresearch-{suffix}.json"
        assert trial.f.pred.sha(p) == lock
        prior.append(json.loads(p.read_text()))
    doc, ref = prior
    results = {}
    err = 0.0
    for name, mask in MASKS.items():
        packed = {key: combine(np.array(x), mask) for key, x in frozen["stats"].items()}
        for key, v in packed.items():
            collapsed = v.reshape(*v.shape[:-2], 144, 4).sum(-1)
            err = max(
                err,
                float(
                    abs(
                        collapsed - np.array(doc["results"][key]["stats"])[..., 1:]
                    ).max()
                ),
            )
        for rule in ("fixed", "best"):
            system = limit.build(doc, ref, (0, 1), 72, rule)
            results[rule + "/" + name] = limit.decide(trial.build(system, packed, doc))
    assert err < 1e-12
    return {
        "run": 5324,
        "registration": REG,
        "sources": [LOCK, limit.LOCK, trial.factor.LOCK],
        "masks": MASKS,
        "exploratory": True,
        "hindsight": True,
        "error": err,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
