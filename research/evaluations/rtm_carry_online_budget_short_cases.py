"""R4685. Attribute post-selected fault losses to observed delivery and rereads."""

import json

import numpy as np
import rtm_carry_online_budget_short_rematch as study
import torch

trial = study.trial
ROOT = study.MAIN.parent
PAIR = ROOT / "rtm-autoresearch-4684-short-rematch.json"
REGISTER = "04fe543ffb44537bc726d9cdc6bb5c80f1de4c9c"
LOCK = "f4615d450407a08171a8a6fc4a32798745890ceceaf60ee4f8c7f107cf2600cb"
METHODS = ("internal", "direct", "relationOff", "F")


def report():
    assert trial.seal.sha(PAIR) == LOCK and trial.seal.sha(study.MAIN) == study.LOCK
    ref = json.loads(PAIR.read_text())["rows"]["Qwen4476/fault/first"]["fixed"]
    doc = json.loads(study.MAIN.read_text())
    pair = ref["bestMinimum"]
    assert pair["histories"] == [4, 13] and pair["cohort"] == 4492
    items, seal, docs = trial.seal.load()
    head, hashes, panels = trial.outcomes(items, seal)
    assert head == doc["publication"] and seal == doc["seal"]
    assert doc["sources"] == {str(k): v for k, v in hashes.items()}
    d = docs[1]
    y, masks = panels[1]
    group = items[15]
    assert group["version"] == 4492
    result = {}
    errors = []
    for t, schedule in enumerate(study.trial.score.SCHEDULES):
        ix = [trial.score.METHODS.index(k) for k in METHODS]
        c = trial.score.CANDIDATES.index("Qwen4476")
        raw = trial.score.independent(d, t, y)[c, ix]
        w = d["prob"][t]
        value = raw * w[None, :, :, None]
        mask = masks["fault"].copy()
        mask[:128] = False
        count = int(mask.sum())
        key = f"shifted/{schedule}/fault"
        old = doc["panels"][1]["rows"][key]
        assert old["count"] == count
        panel = value.sum(2)[:, mask].mean(1)
        for m, g in zip(METHODS, panel, strict=True):
            errors.append(abs(g - old["mean"]["Qwen4476"][m]))
        cases = {}
        for j in pair["histories"]:
            h = 224 + j
            steps = d["steps"][h]
            u, v = int(steps[5]) + 2, int(steps[6])
            late = (v > u) & (np.arange(64) >= v)
            corrected = (d["flips"][h] & 32) > 0
            flow = value[:, h] * mask[h]
            assert not flow[:, :, :u].any()
            rows = {}
            for condition, take in (("corrected", corrected), ("matched", ~corrected)):
                sub = flow[:, take]
                rows[condition] = {
                    "weight": float(w[h, take].sum()),
                    "gain": {
                        stage: dict(
                            zip(
                                METHODS,
                                (sub[:, :, k].sum((1, 2)) / count).tolist(),
                                strict=True,
                            )
                        )
                        for stage, k in (("early", ~late), ("late", late))
                    },
                }
            summed = np.array(
                [
                    sum(
                        a["gain"][stage][m]
                        for a in rows.values()
                        for stage in ("early", "late")
                    )
                    for m in METHODS
                ]
            )
            errors.append(float(abs(summed - flow.sum((1, 2)) / count).max()))
            cases[j] = {
                "timing": [u, v],
                "fault": np.flatnonzero(mask[h]).tolist(),
                "rows": rows,
                "total": dict(zip(METHODS, summed.tolist(), strict=True)),
                "source": group["data"]["groups"]["795"][j]["meta"]["source"],
                "novel": bool(group["data"]["novel"][j]),
                "matchedHistory": bool(group["matched"][j]),
            }
            mask[h] = False
        after = value.sum(2)[:, mask].mean(1)
        check = (
            (panel[0] - sum(c["total"]["internal"] for c in cases.values()))
            * count
            / int(mask.sum())
        )
        errors.extend(
            [
                abs(check - after[0]),
                abs(panel[0] - pair["repeatBefore"][t]),
                abs(after[0] - pair["repeatAfter"][t]),
            ]
        )
        result[schedule] = {
            "before": float(panel[0]),
            "after": float(after[0]),
            "count": count,
            "remaining": int(mask.sum()),
            "cases": cases,
        }
    assert max(errors) < 1e-15
    return {
        "run": 4685,
        "source": LOCK,
        "registration": REGISTER,
        "schedules": result,
        "maxError": float(max(errors)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
