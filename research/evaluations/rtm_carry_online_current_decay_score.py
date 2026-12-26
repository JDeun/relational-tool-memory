"""R2186 and R2188. Attribute return effects, then evaluate decay on fixed decisions."""

import json
import sys

import numpy as np
import rtm_carry_online_current_decay as trial
import torch

review = trial.review
PROTECT = ("change", "fault", "returnedFault", "novel")
PHASES = ("all", "returnedRule", *PROTECT)


def decompose(delta, lag, wrong, masks, draws):
    assert not delta[lag < 0].any()
    pieces = {"total": delta}
    for name, hit in (("confirmed", ~wrong), ("corrected", wrong)):
        pieces[name] = delta * hit[..., None]
        for k, active in (
            ("early", (lag >= 0) & (lag < 4)),
            ("middle", (lag >= 4) & (lag < 16)),
            ("late", lag >= 16),
        ):
            pieces[name + "_" + k] = pieces[name] * active
        np.testing.assert_array_equal(
            pieces[name],
            sum(pieces[name + "_" + j] for j in ("early", "middle", "late")),
        )
    result = {}
    for k in ("returnedRule", "returnedFault"):
        result[k] = {
            name: review.paired.estimate(
                np.einsum("hpt,p->ht", v, review.select.WEIGHT).reshape(3, 128, 64),
                draws,
                masks[k],
            )
            for name, v in pieces.items()
        }
    return result


def gates(row):
    benefit = row["overPersistent"]
    return {
        "return": benefit["returnedRule"]["bounds"][0] > 0,
        "overall": benefit["all"]["bounds"][0] >= -2e-5,
        "protect": all(row["overNone"][k]["mean"] >= 0 for k in PROTECT),
    }


def report(lock):
    assert trial.model.sha(trial.PATH) == lock
    data = trial.prepare()
    with np.load(trial.PATH) as f:
        assert set(f.files) == set(data)
        for k, v in data.items():
            np.testing.assert_array_equal(f[k], v)
    q = data["forecast"]
    allp = np.concatenate((data["base"][None], q.reshape(-1, 384, 9, 64)))
    raw, masks = review.previous.risks(allp)
    risk = raw[1:].reshape(2, 4, 3, 128, 64)
    _, _, matched, y, phase, _ = review.previous.score.prior.prev.source.direct.load()
    for i, k in enumerate(("change", "fault", "returnedRule", "returnedFault"), 1):
        np.testing.assert_array_equal(masks[k], matched[..., None] & (phase == i))
    y = y.reshape(384, 1, 64)
    draws = review.paired.draws()
    rows = {}

    def effects(diff):
        return {k: review.paired.estimate(diff, draws, masks[k]) for k in PHASES}

    for i, policy in enumerate(trial.POLICIES):
        delta = (data["base"] - y) ** 2 - (q[i, 0] - y) ** 2
        parts = decompose(delta, data["lag"][i], data["wrong"][i], masks, draws)
        results = {}
        for j, mode in enumerate(trial.MODES):
            row = {
                "overPersistent": effects(risk[i, 0] - risk[i, j]),
                "overNone": effects(raw[0] - risk[i, j]),
            }
            row["gates"] = gates(row)
            results[mode] = row
        for k, v in parts.items():
            np.testing.assert_allclose(
                v["total"]["mean"],
                results["persistent"]["overNone"][k]["mean"],
                rtol=0,
                atol=1e-14,
            )
        rows[policy] = {"contribution": parts, "modes": results}
    focal = rows["internal"]
    before = focal["contribution"]["returnedRule"]
    checks = focal["modes"]["confirmed"]["gates"]
    return {
        "run": 2188,
        "source": lock,
        "halfLife": 8,
        "draws": len(draws),
        "r2186": bool(before["total"]["mean"] < 0 and before["confirmed"]["mean"] < 0),
        "rows": rows,
        "gates": checks,
        "pass": all(checks.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
