"""R3217–3218. Approximate simultaneous lower bounds for exhaustive partners."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_second_partners as allpairs
import torch

trial = allpairs.trial
rep = trial.pair.rep
NAMES = allpairs.NAMES
SEEDS = (321801, 321802)
SCHEDULES = trial.study.trial.SCHEDULES
ENVS = trial.study.trial.ENVS
ORIGINAL = rep.bootstrap


def report(lock):
    scores, gain, masks = allpairs.load(lock)
    records = []
    details = {}
    for i, n in enumerate(trial.study.data.RUNS):
        results = [allpairs.evaluate(scores[i, :, t], gain[i, t]) for t in range(2)]
        g = {s: u[0] for s, u in zip(SCHEDULES, results, strict=True)}
        jack = np.stack([u[1] for u in results])
        parts = np.stack([u[2] for u in results])
        records.append((g, {k: v[i] for k, v in masks.items()}, jack, parts))
        details[n] = parts.tolist()
        print(n, file=sys.stderr, flush=True)

    def boot(effects, seed):
        i = SEEDS.index(seed)
        sl = slice(128 * i, 128 * (i + 1))
        ps = np.stack([r[2][:, :, sl] for r in records[:-1]])
        delta = np.stack(
            [
                ps[:, t, allpairs.TARGET] - ps[:, t, k]
                for t in range(2)
                for k in range(len(NAMES))
                if k != allpairs.TARGET
            ],
            axis=-1,
        )
        np.testing.assert_allclose(
            delta.mean((0, 1)), effects.mean((0, 1)), atol=1e-15, rtol=0
        )
        return ORIGINAL(delta, seed)

    with patch.object(rep, "bootstrap", boot):
        # The shared summary routine also expects per-history choices. Compute
        # only its phase tables and statistical comparisons here.
        controls = [("internal", k) for k in NAMES if k != "internal"]
        rows, tests = rep.stats(
            NAMES, controls, trial.study.trial.pooled(records[:-1]), ENVS, SEEDS
        )
    with patch.object(trial.study.trial, "NAMES", NAMES):
        pilot = trial.study.trial.single(trial.study.trial.pooled(records[-1:]))
    result = {}
    for key, table, rr in (
        ("five", rows, records[:-1]),
        ("pilot", pilot, records[-1:]),
    ):
        full = [r["mean"] for tag, r in table.items() if tag.endswith("/all")]
        guard = [r["mean"] for tag, r in table.items() if not tag.endswith("/all")]
        assert len(full) == 4 and len(guard) == 20
        parts = np.stack([r[3] for r in rr]).mean(0)
        stats = {}
        for i, env in enumerate(ENVS):
            for t, s in enumerate(SCHEDULES):
                p = parts[t, 4 * i : 4 * (i + 1)].mean(0)
                tag = f"{env}/{s}"
                m = table[tag + "/all"]["mean"]
                assert abs(p[1:].sum() - m["internal"] + m["error"]) < 1e-15
                stats[tag] = dict(
                    zip(("changed", "positive", "negative"), p.tolist(), strict=True)
                )
        result[key] = {
            "rows": table,
            "switch": stats,
            "wins": {k: sum(x["internal"] > x[k] for x in full) for _, k in controls},
            "protected": {k: sum(x[k] >= 0 for x in guard) for k in NAMES},
        }
    passes = all(
        v["lower"] is not None and v["lower"] > 0 for v in tests["contrasts"].values()
    )
    return {
        "run": 3218,
        "input": lock,
        "names": NAMES,
        "seeds": SEEDS,
        "tests": tests,
        "draws": rep.DRAWS,
        "pairs": len(allpairs.I) * 48,
        "parts": details,
        "trials": trial.study.data.RUNS,
        **result,
        "pass": passes
        and min(result["pilot"]["wins"].values()) == 4
        and all(v["protected"]["internal"] == 20 for v in result.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, allow_nan=False))
