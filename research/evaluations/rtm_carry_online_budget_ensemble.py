"""R3373–3380. Combine five inference-time rates and check the variance identity."""

import json

import numpy as np
import rtm_carry_online_budget_cause_score as cause

score = cause.score
data = cause.data
REF = data.root / "rtm-autoresearch-3372-cause-score.json"


def all_rates(first, after, late):
    # initial and refreshed arrays have seed, model, history and path axes
    hold = first[:, 0:1, :, :, None]
    live = np.broadcast_to(hold, (*hold.shape[:-1], 64))
    reset = np.where(late, 1.0, live)
    return np.concatenate(
        [
            np.where(late, after[..., None], first[..., None]),
            live,
            reset,
            np.ones_like(live),
            np.full_like(live, 0.2),
        ],
        axis=1,
    )


def combine(d, initial, after, ref):
    initial = np.stack(initial)
    after = np.stack(after)
    assert initial.shape == after.shape == (5, 6, 2, 2, 256, 9)
    table, _ = score.trial.evaluate(d, initial.mean(0), after.mean(0))
    variance = {}
    residuals = []
    for r, n in enumerate(data.RUNS[5:]):
        i = r + 5
        late = np.arange(64) >= d["nextStep"][i, :, None, None]
        for t, s in enumerate(data.primary.SCHEDULES):
            rates = all_rates(initial[:, :, r, t], after[:, :, r, t], late)
            p = d["first"][i, t]
            q = d["second"][i, t]
            w = d["weight"][i, t, 0]
            pred = p + rates * (q - p)
            var = np.einsum("hp,mhpt->mht", w, pred.var(0))
            for j, env in enumerate(data.primary.gate.prior.ENVS):
                sl = slice(j * 128, j * 128 + 128)
                for phase, mask in zip(data.PHASES, d["masks"][i], strict=True):
                    tag = f"{n}/{env}/{s}/{phase}"
                    v = var[:, sl][:, mask[sl]].mean(1)
                    residuals.extend(abs(table[tag] - ref["average"]["rows"][tag] - v))
                    variance[tag] = v.tolist()
    assert len(residuals) == 480 and max(residuals) < 1e-15
    summary = score.summarize(table)
    source = np.array(ref["average"]["mean"])
    return {
        **summary,
        "variance": variance,
        "maxError": float(max(residuals)),
        "benefit": (np.array(summary["mean"]) - source).tolist(),
    }


def run():
    assert (
        data.sha(REF)
        == "f4c9ae0682b3a3fbf6681d6a23cccb8eaaac864cc19582693774e1d43c428e6c"
        and data.sha(cause.REF)
        == "96db2c3fa0fa041409f79cb4cf353aa0967f52998af46193b6f78014abec170a"
    )
    x, docs = cause.validate()
    original, rows = score.fit.inputs()
    tests = score.train.stages(original, rows)
    result = {}
    for name, path in (("original", cause.REF), ("causes", REF)):
        prior = json.loads(path.read_text())
        first = []
        second = []
        for seed in cause.study.SEEDS:
            if name == "original":
                weights = score.train.output(seed)
                a, b, _ = score.read(seed, tests)
            else:
                weights = cause.study.output(seed)
                a, b, _ = cause.read(seed, docs)
            assert data.sha(weights) == prior["repeats"][str(seed)]["weights"]
            first.append(a)
            second.append(b)
        result[name] = combine(x, first, second, prior)
    return {
        "run": 3380,
        "methods": score.METHODS,
        "sources": [data.sha(cause.REF), data.sha(REF)],
        "models": result,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
