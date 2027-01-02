"""R7764. Propagate the trust score with exact integer path multiplicities."""

from collections import defaultdict

import numpy as np
from rtm_repair_apimemo_verify import _check

_PERIODS = (64, 32, 16, 8)


def _walk(gap, period, cap):
    # Rates are (5 +/- gap)/20. Each step has forty equally likely
    # outcomes, including the fair choice of side in the middle band.
    mass = {0: 1}
    total = 1
    actions = np.empty((64, 3))
    for t in range(64):
        high = 5 + (gap if (t // period) % 2 == 0 else -gap)
        low = 10 - high
        before = [0, 0, 0]
        future = defaultdict(int)
        for score, count in mass.items():
            band = 0 if score >= 3 else 2 if score <= -3 else 1
            before[band] += count
            # Only the selected request supplies an observation. Use
            # the reported side to sign its change or no-change evidence.
            for sign, risk, tickets in ((1, high, 2 - band), (-1, low, band)):
                if not tickets:
                    continue
                for delta, weight in ((3 * sign, risk), (-sign, 20 - risk)):
                    next_score = score + delta
                    if cap is not None:
                        next_score = min(cap, max(-cap, next_score))
                    future[next_score] += count * tickets * weight
        if sum(before) != total or sum(future.values()) != total * 40:
            raise ArithmeticError("Trust update lost probability")
        actions[t] = [amount / total for amount in before]
        mass, total = future, total * 40
    return actions


def _states():
    state = np.empty((4, 4, 2, 2, 64, 3))
    for risk, schedule, memory in np.ndindex(4, 4, 2):
        trace = _walk(risk + 1, _PERIODS[schedule], (6, None)[memory])
        state[risk, schedule, 0, memory] = trace
        # Exchanging high and low negates every score, also after clipping.
        state[risk, schedule, 1, memory] = trace[:, ::-1]
    return state


def _groups(riskgroups, state):
    r = np.asarray(riskgroups)
    if (
        r.shape != (2, 5, 2, 16, 3, 5)
        or r.dtype.kind != "f"
        or not np.isfinite(r).all()
        or r.min() < 0
        or r.max() > 1
    ):
        raise ValueError("Invalid R7760 risk groups")
    out = np.empty((4, 4, 2, 4, 2, 16, 3, 5))
    for i, s, b in np.ndindex(4, 4, 2):
        wrong = b ^ ((np.arange(64) // _PERIODS[s]) % 2)
        follow = r[wrong, i + 1, ..., 2]
        margin = r[wrong, i + 1, ..., 1]
        opposite = r[wrong ^ 1, i + 1, ..., 2]
        oracle = np.broadcast_to(r[0, i + 1, ..., 2], follow.shape)
        arms = np.stack((follow, margin, opposite), axis=-1)
        learned = np.einsum("pta,tmfra->tmfrp", state[i, s, b], arms)
        fixed = np.stack((margin, follow, oracle), axis=-1)
        scores = np.concatenate((learned, fixed), axis=-1)
        out[i, s, b] = scores.reshape(4, 16, 2, 16, 3, 5).mean(1)
    return out


def verify(y, z, s):
    state = _states()
    _check({"state": z["state"]}, {"state": state})
    groups = _groups(y["riskgroups"], state)
    _check({"groups": s["groups"]}, {"groups": groups})
    return {"state": state, "groups": groups}


def report(*, save=False):
    import rtm_repair_memoallocshift_policy as src
    import rtm_repair_memoretrust_policy as p

    sources = (7760, 7762, 7763)
    paths = (src.file(7760, "score"), p.file(7762, "policy"), p.file(7763, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7764,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Propagate integer counts over forty outcomes per update. Mix the three pre-check actions with family-specific response rates, then average each sixteen-step window.",
    }
    if save:
        p.io.save(p.file(7764, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
