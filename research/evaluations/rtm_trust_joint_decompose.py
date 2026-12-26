"""R1342. Reanalyse signed outcomes, holding the timing and provenance strata fixed."""

import json

import numpy as np
import rtm_trust_joint_trial as trial
import torch

score, b = trial.grade.score, trial.b
KEY = "78e520179dfa90b744c269669cf8abafdb392462a38d64943a74db467fab74f1"


def contrasts(a, b, c, d):
    moves = {
        "locationEight": a - b,
        "locationConflict": c - d,
        "checkActive": a - c,
        "checkQ75": b - d,
    }
    loc = (moves["locationEight"] + moves["locationConflict"]) / 2
    check = (moves["checkActive"] + moves["checkQ75"]) / 2
    interaction = moves["checkQ75"] - moves["checkActive"]
    np.testing.assert_allclose(loc + check, a - d, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        interaction,
        moves["locationConflict"] - moves["locationEight"],
        atol=1e-12,
        rtol=0,
    )
    return moves | {
        "location": loc,
        "confirmation": check,
        "interaction": interaction,
        "total": a - d,
    }


def evaluate(items, arms, y, phase, counts, ref):
    matched = np.asarray([e["matched"] for e in items], bool)
    assert (matched.reshape(4, 2, 16).sum(2) == 8).all()

    def take(x, valid=True):
        return np.asarray(x)[matched == valid].reshape(4, 2, 8, 64)

    losses = {k: (v - y) ** 2 for k, v in arms.items()}
    for k, x in losses.items():
        if k != "force":
            assert abs(take(x).mean() - ref["brier"][k]) < 1e-12
            assert abs(take(x, False).mean() - ref["mismatchedBrier"][k]) < 1e-12
    d = contrasts(
        *(
            take(losses[k])
            for k in ("active_eight", "q75_eight", "active_conflict", "q75_conflict")
        )
    )
    masks = {"all": np.ones_like(take(phase), bool)}
    masks.update({k: take(phase) == i for i, k in enumerate(score.NAMES) if i > 0})
    rows = {
        k: {name: score.compare(a, mask, counts) for name, a in d.items()}
        for k, mask in masks.items()
    }
    for k, data in rows.items():
        result = ref["vs"]["active_eight"] if k == "all" else ref["vsActive"][k]
        assert data["total"] == result
    assert rows["all"]["checkQ75"] == ref["vs"]["q75_eight"]
    np.testing.assert_array_equal(take(arms["age_both"]), take(arms["force"]))
    np.testing.assert_array_equal(
        take(arms["age_both"], False), take(arms["ignore"], False)
    )
    return {
        "decomposition": rows,
        "reuse": score.compare(
            take(losses["ignore"] - losses["age_both"]), masks["all"], counts
        ),
        "exclude": score.compare(
            take(losses["force"] - losses["ignore"], False), masks["all"], counts
        ),
    }


def report():
    ref = json.loads(
        (trial.trial.root / "rtm-autoresearch-1324-trial.json").read_bytes()
    )
    items, direct, extra, key = trial.load()
    assert ref["commitment"] == key == KEY
    head = trial.verify.publication([trial.SEAL, *trial.files()], ref["publication"])
    outcomes = []
    for item in items:
        v = item["version"]
        path = trial.target(v)
        assert trial.sha(path) == ref["targets"][str(v)]
        raw = b.fresh.read(path)
        assert raw["publication"] == head
        outcomes.append(trial.decode(v, item, raw, key))
    y, phase = map(np.stack, zip(*outcomes, strict=True))
    arms = direct | {k: z[..., 1].sum(-1) for k, z in extra.items()}
    arms["force"] = np.array([e["force"] for e in items])
    counts = score.draws()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        panels[name] = evaluate(
            items[sl],
            {k: v[sl] for k, v in arms.items()},
            y[sl],
            phase[sl],
            counts,
            ref["panels"][name],
        )
    return {
        "run": 1342,
        "commitment": key,
        "newTargets": 0,
        "eligible": False,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
