"""R1078. Precommit one confirm decision using only the unmodified degraded stream."""

import numpy as np
import rtm_age_audit_early as early
import torch

trial = early.trial
full, b, digest, root = trial.full, trial.b, trial.digest, trial.root
PATH = root / "rtm-autoresearch-1078-choices.json.gz"


def choices(args, ref):
    first, prior, rows, ledger, h = args
    steps = sorted(ledger)[:4]
    at = steps[-1]
    mismatch = np.array([rows[t][3] != ledger[t] for t in steps])
    idx = early.stop(mismatch)
    # Unseen future slots are still possible and have the intact path likelihood.
    _, p, w = full.paths(
        (first, prior, rows[: at + 1], {t: ledger[t] for t in steps}, h)
    )
    np.testing.assert_allclose((p * w).sum(0), ref[: at + 1], atol=1e-10, rtol=0)
    delayed = trial.choose(p[:, -1], w[:, -1], mismatch)
    assert idx == early.stop(mismatch[: idx + 1])
    return {
        "steps": steps,
        "values": [int(ledger[t]) for t in steps],
        "first": idx,
        "late": {
            k: delayed[k].tolist() for k in ("posterior", "disagreement", "uniform")
        },
    }


def prepare():
    ref = b.fresh.read(full.PATH)
    assert digest(ref) == full.LOCK
    rows = []
    for j, ((i, g), args) in enumerate(full.cases(range(20))):
        z = choices(args, np.array(ref["forecasts"]["reassess"][j]))
        assert z["steps"] == ref["steps"][j][:4]
        rows.append({"cohort": i, "group": g, **z})
    assert len(rows) == 192
    return {"run": 1078, "source": full.LOCK, "entries": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
