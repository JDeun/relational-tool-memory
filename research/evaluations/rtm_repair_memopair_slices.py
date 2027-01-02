"""Descriptive checks of concentration, calibration and exact transfer. Run after scoring."""

import json

import numpy as np
import rtm_repair_memopair_data as p
import rtm_repair_memopairall_policy as allpairs
import rtm_repair_memopairroute_policy as rep
import rtm_repair_memopairtop_policy as top
from rtm_repair_memoauditwhich_score import paths


def read(src, n, tag="score"):
    return p.io.load(src.file(n, tag), p.PINS[n])


def leave_one_out(diff, index):
    changes = np.array([diff[index != j].mean() for j in np.unique(index)])
    return [float(changes.min()), float(changes.max())]


def permission(m):
    import rtm_repair_memorevoke_data as scope
    from rtm_repair_memorevoke_text import TEST

    v = read(scope, 8287, "data")
    gate = read(scope, 8290, "policy")
    capture = read(scope, 8288 + m, p.MODELS[m])
    allow = set(np.array(TEST)[:, :, 1].flat)
    order = np.argsort(
        [
            2 * i + int(text in allow)
            for i, text in zip(v["testIndex"], v["testText"], strict=True)
        ]
    ).reshape(-1, 2)
    hidden = capture["testQuery"][order].astype(float)
    unit = hidden / np.linalg.norm(hidden, axis=-1, keepdims=True)
    score = gate["scores"][m, order, 0]
    return {
        "exactCollision": int(np.all(hidden[:, 0] == hidden[:, 1], axis=1).sum()),
        "medianCosine": float(np.median((unit[:, 0] * unit[:, 1]).sum(1))),
        "enabledRanksHigher": int((score[:, 1] > score[:, 0]).sum()),
        "equalScore": int((score[:, 1] == score[:, 0]).sum()),
        "ordinaryAllowed": gate["allow"][m, 256:].sum(0).tolist(),
    }


def breakdown(m):
    h = read(p, 8275, "policy")
    result = read(p, 8276)
    prior = read(rep, 8278, "policy")
    comparison = read(rep, 8279)
    all_h = read(allpairs, 8281, "policy")
    grid = read(allpairs, 8282)
    proposed = read(top, 8284, "policy")
    z = read(top, 8285)
    raw = read(p, 8273 + m, p.MODELS[m])
    kind = result["kind"]
    en = result["group"] < 8
    joint = kind >= 6
    sets = {
        "enJoint": en & joint,
        "koJoint": ~en & joint,
        "enOther": en & ~joint,
        "koOther": ~en & ~joint,
    }
    chosen = paths(prior, result["repReply"], comparison["observed"])[:, m, ..., 0]
    matches = chosen == result["target"][None, ..., None]
    good = (matches | ~result["repKeep"][None, m, :, :, None]).all(2)
    rep_gain = good[..., 0].astype(int) - good[..., 1]
    gains = z["byWording"][m] - grid["byWording"][m, :, 0, 4]
    peak = grid["byWording"][m, :, 0, 0]
    drop = grid["byWording"][m, :, 0, 2]
    diff = peak - drop
    p1, p2 = np.sort(proposed["mass"][m], axis=-1)[..., -2:][..., ::-1].transpose(
        2, 0, 1
    )
    bound = p1 + p2
    old = all_h["value"][m, ..., 0]
    noisy = np.maximum(p1, 0.9 * bound)
    np.testing.assert_allclose(bound, z["bound"][m], atol=1e-12)
    hard = h["actions"][m, ..., 5]
    direct = h["actions"][m, ..., 10]
    idx = np.arange(128), result["reply"][m]
    use = result["keep"][m]
    tie = h["tie"][m]
    hist = h["index"][m]
    groups = {}
    for k, v in sets.items():
        groups[k] = [
            int(v.sum()),
            int(rep_gain[:, v].sum()),
            int(diff[v].sum()),
            int(gains[v].sum()),
        ]
    return {
        "model": p.MODELS[m],
        "permission": permission(m),
        "byGroup": groups,
        "replication": {
            "selected": int(prior["audit"][m].sum()),
            "positive": (rep_gain > 0).sum(1).tolist(),
            "negative": (rep_gain < 0).sum(1).tolist(),
            "leaveRecord": leave_one_out(rep_gain.mean(0), prior["index"][m]),
        },
        "partial": {
            "ties": np.bincount(tie, minlength=4)[1:].tolist(),
            "past": int(h["audit"][m].sum()),
            "uniqueRecords": len(np.unique(hist)),
            "hardDisagree": int((hard[idx][use] != direct[idx][use]).sum()),
            "rowDivergenceBothReplies": int((hard != direct).sum()),
            "restore": bool(h["restored"][m]),
            "generalOff": bool(h["general"][m]),
            "slotSeconds": float(raw["timing"][raw["paths"] == "slot0"].item()),
            "offSeconds": float(raw["timing"][raw["paths"] == "off0"].item()),
        },
        "allPairs": {
            "coverage": int(gains.size * 28),
            "pastBetter": int(all_h["pastBetter"][m].sum()),
            "gapAudit": int(all_h["audit"][m].sum()),
            "questionChanged": int((all_h["choice"][m] != proposed["choice"][m]).sum()),
            "belowBound": int((old < bound - 1e-12).sum()),
            "modelRate": [float(v.mean()) for v in (p1, old, bound, noisy)],
            "ignoreAtTenPercent": int((p1 > 9 * p2 + 1e-12).sum()),
            "alwaysSameRule": int(
                (np.diff(proposed["noisy"][m, :, :, 1], axis=-1) == 0).sum()
            ),
            "discountLeaveRecord": leave_one_out(diff / 28, hist),
            "probeLeaveRecord": leave_one_out(gains / 28, hist),
            "maskImproved": int((z["byMask"][m] > grid["byMask"][m, :, 0, 4]).sum()),
            "maskHarmed": int((z["byMask"][m] < grid["byMask"][m, :, 0, 4]).sum()),
        },
    }


if __name__ == "__main__":
    print(json.dumps([breakdown(j) for j in range(2)], indent=2))
