"""R2281–2283. Additive timing and verification outcome decomposition."""

import json

import numpy as np
import rtm_carry_online_current_alarm_trial as trial
import torch

seal = trial.seal
NAMES = (
    "internalFirst",
    "otherFirst",
    "bothAgree",
    "onlyInternalCorrected",
    "onlyOtherCorrected",
    "bothCorrected",
)
CONTROLS = ("direct", "relationOff", "table_ordinal")


def groups(start, choices, flips):
    assert choices.min() >= 0 and choices.shape == start.shape
    a, b = start[..., None] + 2 <= np.arange(64)
    u, v = (((flips >> choices) & 1) != 0)[..., None]
    different = (choices[0] != choices[1])[..., None]
    both = a & b & different
    masks = np.stack(
        [a & ~b, b & ~a, both & ~u & ~v, both & u & ~v, both & ~u & v, both & u & v]
    )
    np.testing.assert_array_equal(masks.sum(0), (a | b) & different)
    return masks


def parts(doc, y, k):
    idx = [0, trial.NAMES.index(k)]
    masks = groups(doc["start"][idx], doc["choices"][idx], doc["flips"])
    p, q = doc["forecast"][idx]
    unused = ~masks.any(0)
    np.testing.assert_array_equal(p[unused], q[unused])
    d = (q - p) * (q + p - 2 * y[:, None])
    result = np.einsum("chpt,hpt,p->cht", masks, d, trial.W)
    risk = np.einsum(
        "hpt,p->ht", (q - y[:, None]) ** 2 - (p - y[:, None]) ** 2, trial.W
    )
    np.testing.assert_allclose(result.sum(0), risk, atol=1e-14, rtol=0)
    return result


def report():
    items, key, doc = seal.load()
    ref = trial.report(items, key, doc)
    decoded = [
        trial.decode(item, trial.panel.b.fresh.read(seal.target(item["version"])), key)
        for item in items
    ]
    y, phase = map(np.concatenate, zip(*decoded, strict=True))
    matched = np.array([item["matched"] for item in items], bool).reshape(256)
    masks = {
        "all": np.ones_like(y, bool),
        "matchedReturn": (phase == 3) & matched[:, None],
    }
    values = {name: parts(doc, y, name) for name in CONTROLS}
    rows = {}
    for i, schedule in enumerate(("usual", "shifted")):
        s = slice(128 * i, 128 * (i + 1))
        draws = trial.draws(seal.SEEDS[i])
        rows[schedule] = {}
        for name, d in values.items():
            rows[schedule][name] = {}
            for k, m in masks.items():
                group = {
                    n: trial.old.effect(v[s], m[s], draws)
                    for n, v in zip(NAMES, d, strict=True)
                }
                main = ref["rows"][schedule]["internal"]["gains"][name][k]
                if main["n"]:
                    assert (
                        abs(sum(v["mean"] for v in group.values()) - main["mean"])
                        < 1e-14
                    )
                for n, v in (("one", d[:2]), ("both", d[2:])):
                    group[n] = trial.old.effect(v[:, s].sum(0), m[s], draws)
                rows[schedule][name][k] = group
    return {
        "run": 2283,
        "seal": key,
        "rows": rows,
        "prediction": all(
            abs(row["direct"]["all"]["both"]["mean"])
            > abs(row["direct"]["all"]["one"]["mean"])
            for row in rows.values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
