"""R4962. Suppress updates when verification favors a fault over rule change."""

import json

import numpy as np
import rtm_carry_online_budget_correction_moments as moments
import torch

REG = "a13fc91b35bf8b792b716d63aad07cdfbd243654"
old = moments.old
f = moments.trial.f
INDEX = (0, 1, 2, 3, 6)
RULES = (
    "ignore",
    "always",
    "avoidFault",
    "onlyFault",
    "correct",
    "correctAvoidFault",
    "correctOnlyFault",
)


def policies(x, steps, flips):
    assert x.shape == (2, 256, 2, 9, 3)
    assert x.min() >= 0 and x.sum(-1).max() < 1 + 1e-12
    c0, b0 = x[0, ..., 0], x[0, ..., 1]
    c1, b1 = x[1, ..., 0], x[1, ..., 1]
    s = b1 * c0 - b0 * c1 > 1e-12
    due = steps[:, 5] + 2
    later = steps[:, 6]
    k = np.arange(64)
    live = np.broadcast_to(k >= due[:, None, None], (256, 9, 64))
    corrected = live & ((flips[..., None] & 32) != 0)
    fault = np.where(
        (k >= later[:, None, None]) & (later > due)[:, None, None],
        s[:, 1, :, None],
        s[:, 0, :, None],
    )
    result = np.stack(
        [
            np.zeros_like(live),
            live,
            live & ~fault,
            live & fault,
            corrected,
            corrected & ~fault,
            corrected & fault,
        ]
    )
    cursor = np.zeros((256, 9), dtype=bool)
    for j in range(64):
        cursor[due == j] = s[due == j, 0]
        read = (later > due) & (later == j)
        cursor[read] = s[read, 1]
        assert np.array_equal(cursor, result[3, ..., j])
    assert not (result & ~live).any()
    assert np.array_equal(result[2] ^ result[3], live)
    assert np.array_equal(result[5] ^ result[6], corrected)
    count, error = old.value.factor.panel.prefix.audit(
        np.moveaxis(result.astype(float), 0, -1), steps, flips
    )
    assert count > 0 and error == 0
    return result, count


def evaluate(i, doc, y, masks, ref):
    prob, _ = old.inputs(i, doc)
    with np.load(old.value.path(i)) as z:
        state = z["state"]
    rows = {}
    error = 0.0
    counts = []
    for t, sched in enumerate(old.forecast.SCHEDULES):
        flags, count = policies(state[:, t], doc["steps"], doc["flips"])
        counts.append(int(count))
        a = doc["one"][t]
        w = doc["prob"][t]
        delta = np.zeros((3, 5, 256, 9, 64))
        for step in f.changes(doc, t, prob[t]):
            x = step[:, INDEX]
            assert (x + a).min() > -1e-12 and (x + a).max() < 1 + 1e-12
            assert not np.where(flags[1], 0, x).any()
            delta += x * (2 * (y[:, None] - a) - x) / 5
        for j, env in enumerate(old.ENVS):
            for phase, mask in masks.items():
                key = f"{env}/{sched}/{phase}"
                valid = mask & ((np.arange(256) // 128 == j)[:, None])
                q = flags * (w[..., None] * valid[:, None]) / valid.sum()
                rates = q.sum(axis=(1, 2, 3))
                gain = np.einsum("amhpr,bhpr->amb", delta, q, optimize=True)
                assert not gain[:, :, 0].any()
                for rule, trial in [(1, "primary"), (4, "secondary")]:
                    target = np.array(ref[trial]["panels"][i]["rows"][key]["means"])[
                        :, INDEX
                    ]
                    error = max(
                        error,
                        float(abs(gain[:, :, rule] - target).max()),
                        float(
                            abs(
                                gain[:, :, rule]
                                - gain[:, :, rule + 1]
                                - gain[:, :, rule + 2]
                            ).max()
                        ),
                    )
                    assert abs(rates[rule] - rates[rule + 1] - rates[rule + 2]) < 1e-14
                rows[key] = {"gain": gain.tolist(), "eligible": rates.tolist()}
    assert error < 1e-14
    return {
        "audit": error,
        "prefix": counts,
        "rows": rows,
        "source": moments.trial.seal.sha(old.value.path(i)),
    }


def report():
    path = moments.ROOT / "rtm-autoresearch-4940-archive-comparisons.json"
    assert moments.trial.seal.sha(path) == moments.LOCK
    ref = json.loads(path.read_text())
    items, key, docs = old.trial.seal.load()
    head, files, labels = old.trial.outcomes(items, key)
    assert old.value.pred.sha(old.value.TRIAL) == old.value.LOCK
    prev = json.loads(old.value.TRIAL.read_text())
    assert (
        prev["publication"] == head
        and prev["seal"] == key
        and prev["sources"] == {str(k): v for k, v in files.items()}
    )
    panels = [
        evaluate(i, doc, *label, ref)
        for i, (doc, label) in enumerate(zip(docs, labels, strict=True))
    ]
    assert len(panels) == 4
    averaged = {
        k: {
            field: np.mean([p["rows"][k][field] for p in panels], axis=0).tolist()
            for field in ("gain", "eligible")
        }
        for k in panels[0]["rows"]
    }
    return {
        "registration": REG,
        "run": 4962,
        "source": moments.LOCK,
        "rules": RULES,
        "methods": [f.METHODS[j] for j in INDEX],
        "arms": old.ARMS,
        "panels": panels,
        "means": averaged,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2))
