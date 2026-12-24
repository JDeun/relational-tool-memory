"""Post-seal analysis of the shared Dory cache intervention."""

import json

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_key as protocol
from rtm_repair_memodaydory_keycheck import replay
from rtm_repair_memodaydory_keyexact import expected
from rtm_repair_memodaydory_keyplan import preference
from rtm_repair_memodaydory_keyproof import verify
from rtm_repair_memodaydory_sentinelscore import endpoints, join


def forward(plan, correct):
    """Independent conditional-probability recursion for the expected accuracy."""

    # Vectorize over the three controllers and effective keys, incl. absent.
    def solve(rho, q, e):
        fresh = np.array([1 - q, q])
        valid = np.tile([0, 1, -1], 3)
        modes = np.repeat([0, 1, 2], 3)
        prior = np.broadcast_to(fresh, (9, 32, 2)).copy()

        def visit(node, labels, dist, prob):
            if node >= 256:
                flips = plan["flip"][node - 256, labels].astype(int)
                return prob * dist[:, np.arange(32), flips].sum(1)
            a = plan["action"][node]
            site = np.flatnonzero(labels == a)[0]
            selected = plan["key"][modes, node]
            rate = np.where(selected == valid, rho / 4, rho) if a else np.zeros(9)
            reward = np.zeros(9)
            for bit in range(2):
                likelihood = np.where(np.arange(2) == bit, 1 - e, e)
                if a:
                    likelihood = (
                        rate[:, None] * (bit == a - 1)
                        + (1 - rate[:, None]) * likelihood
                    )
                child = dist.copy()
                joint = dist[:, site] * likelihood
                p = joint.sum(1)
                child[:, site] = joint / np.where(p > 0, p, 1)[:, None]
                new = labels.copy()
                new[site] = 1 + bit if a == 0 else 2 + a + bit
                reward += visit(2 * node + bit, new, child, prob * p)
            return reward

        return visit(1, np.zeros(32, int), prior, np.ones(9)).reshape(3, 3)

    answer = np.empty((4, 3, 2, 6))
    for c, rho in enumerate((0, 0.5, 1)):
        for t, (q, e) in enumerate(((1 / 32, 12 / 32), (12 / 32, 1 / 32))):
            v = solve(rho, q, e)
            answer[3, c, t] = v[0, 2]
            for link, p in enumerate((correct, 0.5, 1 - correct)):
                rates = np.array([0.5, p, 0.5, 0.5, p])
                rows = v[[0, 0, 0, 1, 2]]
                answer[link, c, t, 0] = v[0, 2]
                answer[link, c, t, 1:] = rows[:, 0] * rates + rows[:, 1] * (1 - rates)
    return answer


def time_report(raw, plan, meta):
    # All four phases and all copies, histories and links count equally.
    ns = raw["ns"].reshape(-1, 6, 2) / 1000
    return {
        "wallUs": np.quantile(ns[:, :, 0], [0.5, 0.95, 0.99], axis=0).T.tolist(),
        "cpuUs": np.quantile(ns[:, :, 1], [0.5, 0.95, 0.99], axis=0).T.tolist(),
        "perArm": len(ns),
        "sqliteBytes": int(np.prod(raw["pages"])),
        "planArrayBytes": sum(v.nbytes for v in plan.values()),
        "capturePeakBeforeSaveBytes": meta["peakBytesBeforeSave"],
    }


def crossed(hits, observed, language):
    arms, scores, yes, _ = endpoints(language, protocol.META["language"])
    if len(arms) != 13:
        raise ValueError("Expected 13 fixed response paths")
    result = {}
    match = ((scores > 0) == yes).mean((1, 2, 3))
    opposite = ((scores[..., ::-1] > 0) == yes).mean((1, 2, 3))
    for source, label in ((hits, "expected"), (observed, "observed")):
        value, beta = join(source, scores, yes)
        checked = np.stack(
            [
                source * m + (32 - source) * o
                for m, o in zip(match, opposite, strict=True)
            ]
        )
        np.testing.assert_allclose(value, checked, rtol=0, atol=2e-13)
        result[label] = value.tolist()
    return {"paths": list(arms), "slope": beta.tolist(), **result}


def report(folder, digest):
    path = folder / "key.json"
    raw = io.load(path, digest)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in protocol.META.items()):
        raise ValueError("Unexpected data or registration")
    plan = {k: raw[k] for k in ("action", "key", "flip")}
    route, table, belief = protocol.source()
    proof = verify(plan, table, belief, preference())
    bank = protocol.bank_for(route)
    for name, arr in bank.items():
        np.testing.assert_array_equal(raw[name], arr, strict=True)
    audit = replay(bank, plan, raw)
    exact = expected(plan)
    reference = forward(plan, exact["preference"])
    hits = np.array(exact["hits"])
    np.testing.assert_allclose(hits, reference, atol=2e-12, rtol=0)
    audit["expectationError"] = float(abs(reference - hits).max())
    matched = raw["pred"] == bank["truth"][:, None, None, :, None, None, :]
    by = matched.sum(-1).mean(0)
    measured = by[:, :, :, 1]
    np.testing.assert_array_equal(by[:, :, :, :2], by[:, :, :, 2:])
    switched = (raw["replica"][:, :, :, :, 1] >= 2) & (
        raw["replica"][:, :, :, :, 1]
        != bank["initial"][:, None, None, None, :, None] + 2
    )
    change = switched.any(-1).mean((0, 2, 3))
    if change[:, :4].any():
        raise ValueError("Fixed policy switched keys")
    retry = (raw["replica"][:, :, :, :, 1] > 0).sum(-1).mean((0, 2, 3))
    preferred = bank["initial"][:, 2, None] == bank["effective"][:, :3]
    summary = {
        "observedPreference": preferred.mean(0).tolist(),
        "expected": hits.mean((1, 2)).tolist(),
        "observed": measured.mean((1, 2)).tolist(),
        "everOpposite": change.tolist(),
        "meanRepeats": retry.tolist(),
        "observedByPhase": by.tolist(),
    }
    cross = crossed(hits, measured, io.ROOT / "rtm-dory2-cpu-twostate-298d86319")
    return {
        "seal": digest,
        "arms": protocol.META["arms"],
        "links": protocol.META["links"],
        "exact": exact,
        "sample": summary,
        "proof": proof,
        "audit": audit,
        "resources": time_report(raw, plan, meta),
        "language": cross,
    }
