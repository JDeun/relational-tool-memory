"""R3122–3124. Apply the same saved trust fractions to twelve signal paths."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_table as train
import torch

frozen, trial, b = train.frozen, train.trial, train.b
TABLE = b.SOURCE.with_name("rtm-autoresearch-3121-table.json")
OLD = b.SOURCE.with_name("rtm-autoresearch-3098-timing.json")
NAMES = trial.NAMES[:-1]


def compare(rows):
    verdict = {}
    for name in frozen.CANDIDATES:
        tests = [
            row for tag, row in rows.items() if tag.endswith(("/all", "/matchedReturn"))
        ]
        gains = np.array(
            [[r[name] - r[k] for k in trial.controls(name)] for r in tests]
        )
        assert gains.shape == (8, 5)
        verdict[name] = {
            "wins": (gains > 0).sum(0).tolist(),
            "allWins": int((gains.min(1) > 0).sum()),
            "losses": [
                k
                for k, r in rows.items()
                if k.endswith("/all") and r[name] < r[name + "-original"]
            ],
            "failures": [
                k for k, r in rows.items() if not k.endswith("/all") and r[name] < 0
            ],
        }
    return verdict


def score(doc, y, masks, steps, flips, verified, weights):
    rows = {}
    checks = []
    for t, schedule in enumerate(frozen.SCHEDULES):
        p = doc["forecast"][t, :-1]
        base = doc["forecast"][t, -1]
        cells = train.indicators(
            steps, doc["stop"][t], flips, doc["choices"][t], base, verified
        )
        alpha = np.ones_like(base) if weights is None else weights[1][cells[weights[0]]]
        assert alpha.min() >= 0 and alpha.max() <= 1
        pred = np.where(alpha == 1, p, base + alpha * (p - base))
        n, err = b.delay.prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
        checks.append([n, err])
        assert n > 0 and err < 1e-10
        target = y[:, None, :]
        gain = (base - target) ** 2 - (pred - target) ** 2
        original = (base - target) ** 2 - (p - target) ** 2
        risks = np.einsum("mhpt,p->mht", np.concatenate([gain, original]), trial.W)
        for i, env in enumerate(("usual", "shifted")):
            s = slice(128 * i, 128 * (i + 1))
            for label, mask in masks.items():
                tag = f"{env}/{schedule}/{label}"
                values = risks[:, s][:, mask[s]].mean(axis=1)
                rows[tag] = dict(
                    zip(
                        (*NAMES, *(name + "-original" for name in NAMES)),
                        values.tolist(),
                        strict=True,
                    )
                )
    return {"rows": rows, "decision": compare(rows), "prefix": checks}


def report(lock, old):
    assert trial.seal.sha(TABLE) == lock and trial.seal.sha(OLD) == old
    tables = json.loads(TABLE.read_text())
    assert tables["source"] == frozen.LOCK
    prior, doc, y, masks, steps, flips = b.delay.load(old)
    with np.load(frozen.data.PATH) as f:
        verified = f["verified"]

    def run(weights):
        return score(doc, y, masks, steps, flips, verified, weights)

    ref = run(None)
    comparisons = []
    for tag, row in prior["rows"].items():
        for n, r in row.items():
            comparisons.append(abs(ref["rows"][tag][n] - r["total"]))
    assert max(comparisons) < 1e-12 and len(comparisons) == 120
    results = {"original": ref}
    for level, data in tables["tables"].items():
        for key, x in data["fractions"].items():
            results[f"{level}/{key}"] = run((level, np.array(x)))
    return {
        "run": 3124,
        "source": lock,
        "timing": old,
        "controls": frozen.CONTROLS,
        "maxError": max(comparisons),
        "results": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, indent=2, allow_nan=False))
