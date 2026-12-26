"""R1130. Compare downside veto, equal-cost shrinkage and simple half steps."""

import numpy as np
import rtm_timing_budget_score as previous
import torch

trial = previous.trial
score, b, digest = trial.score, trial.b, trial.digest
PATH = trial.study.trial.archive(1130)


def proposals(law, raw):
    p, _, d, _ = trial.info.factors(law)
    sign, a = trial.swap.split(raw - p)
    h = np.maximum(0, (-sign[..., None] * d).max(-1))
    ok = a > h + 1e-12
    steps = {"price": np.where(ok, (a - h) / 2, 0.0), "veto": a * ok, "half": a / 2}
    return {
        name: trial.policy(law, np.clip(p + sign * x, 0, 1))
        for name, x in steps.items()
    }


def prepare():
    _, x = trial.study.trial.read()
    law = x.numpy().reshape(*trial.study.trial.replay.shape, 3, 2)
    p = law[..., 1].sum(-1)
    outputs, stats = {}, {}
    base = b.fresh.read(trial.PATH)
    assert digest(base) == previous.LOCK
    for run, lock in score.LOCKS.items():
        source = b.fresh.read(trial.study.trial.archive(run))
        assert digest(source) == lock
        for name, v in source["predictions"].items():
            if not name.endswith("_both"):
                continue
            raw = np.asarray(v)
            k = f"r{run}_{name}"
            np.testing.assert_allclose(
                trial.policy(law, raw)[0],
                base["predictions"][k + "_roll"],
                atol=1e-12,
                rtol=0,
            )
            rev = proposals(law[..., ::-1], 1 - raw)
            for mode, (a, cost) in proposals(law, raw).items():
                np.testing.assert_allclose(a + rev[mode][0], 1, atol=1e-10, rtol=0)
                np.testing.assert_allclose(a[:, :, 0], p[:, :, 0], atol=1e-12, rtol=0)
                label = k + "_" + mode
                outputs[label] = a.tolist()
                stats[label] = {
                    "active": int((abs(a - p) > 1e-14).sum()),
                    "proposed": int((abs(raw - p) > 1e-12).sum()),
                    "overSingle": int((cost > trial.eps + 1e-12).sum()),
                    "max": float(cost.max()),
                    "mean": float(cost.mean()),
                    "peakPrefixAverage": float(
                        (cost.cumsum(-1) / np.arange(1, 65)).max()
                    ),
                }
    assert len(outputs) == 21
    return {
        "runs": [1130],
        "source": previous.LOCK,
        "costs": stats,
        "predictions": outputs,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
