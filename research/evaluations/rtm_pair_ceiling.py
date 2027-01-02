"""R836. Hindsight ceilings for the exact four-of-eight follow-up decision."""

import json

import numpy as np
import rtm_pair_second_check as second

study, ROOT = second.study, second.ROOT


def evaluate(v):
    arc = study.b.fresh.read(ROOT / f"rtm-autoresearch-{v}-probe-evidence.json.gz")
    s = arc["sealed"]
    ref = json.loads((ROOT / f"rtm-autoresearch-{v}-forecast-commitment.json").read_bytes())
    assert ref["commitment"] == arc["seal"] == study.digest(s)
    with second.audit.rep.activate(v):
        y = study.run.outcomes(arc)[:, None, :8]
    p = s["predictions"]
    first = np.asarray(s["actions"]["qwen-2b"]["value"])
    delta = (np.asarray(p["checked"]) - y[..., None]) ** 2 - ((np.asarray(p["both"]) - y) ** 2)[..., None]
    eight = delta.mean(2)
    scores = {"bestEight": eight, "bestFirst": delta[:, :, 0, :]}
    losses = second.evaluate(v, scores)[0]
    assert losses["bestEight"].mean() <= losses["bestFirst"].mean() + 1e-12
    assert losses["bestFirst"][:, :, 0].mean() <= losses["bestEight"][:, :, 0].mean() + 1e-12
    # Check the expected top-four objective independently of the tie-split weights.
    optimal = []
    for block, schedule in enumerate(second.half.schedules()[v]):
        for cfg in schedule:
            idx = second.SLOT + 8 * block, cfg
            prob = first[idx][second.SLOT, second.CHOICES].prod(-1)
            sorted_gains = np.sort(eight[idx][second.SLOT, second.CHOICES], axis=-1)
            optimal.append(float(prob @ sorted_gains[:, 4:].sum(-1) / 8))
    assert abs(np.mean(optimal) - (losses["first"] - losses["bestEight"]).mean()) < 1e-12
    return {k: {"eight": float(m.mean()), "first": float(m[:, :, 0].mean())} for k, m in losses.items()} | {
        "harm": float(((eight < -1e-12) * first).sum(-1).mean()),
        "help": float(((eight > 1e-12) * first).sum(-1).mean()),
    }


if __name__ == "__main__":
    rows = {str(v): evaluate(v) for v in second.audit.rep.families}
    ref = json.loads((ROOT / "rtm-autoresearch-835-linear.json").read_bytes())
    direct = ref["models"]["qwen-2b"]["brier"]["linear"]
    assert direct == ref["models"]["olmo-1b"]["brier"]["linear"]
    best = float(np.mean([r["bestEight"]["eight"] for r in rows.values()]))
    head = float(np.mean([r["bestFirst"]["eight"] for r in rows.values()]))
    harm = float(np.mean([r["harm"] for r in rows.values()]))
    study.b.decoder.print_report(
        {
            "run": 836,
            "newTargets": 0,
            "families": rows,
            "directLinear": direct,
            "harm": harm,
            "bestEight": best,
            "bestFirst": head,
            "headroom": direct - best,
            "horizonGap": head - best,
            "impossibleOnSample": direct - best < 0.0005,
            "studyHorizon": head - best >= 0.001,
        }
    )
