"""R5341. Change the evidence passed to frozen gains on the original observations."""

import json
from functools import partial

import numpy as np
import rtm_carry_online_budget_duration_reweight as direct
import torch

local = direct.local
prior, joint, risk, f = local.prior, local.joint, local.risk, local.f
NAMES = ("duration", *local.NAMES[1:6], "original", *local.NAMES[7:])


def restore(old):
    models = [
        local.TwoGain(torch.tensor(s, dtype=torch.float64)) for s in old["moments"]
    ]
    for m, t, c in zip(models, old["tables"], old["refit"], strict=True):
        np.testing.assert_array_equal(m.table.numpy(), t)
        np.testing.assert_array_equal(m.common.numpy(), c)
    return models


class Observer:
    def __init__(self, study, folder):
        self.study = study
        self.folder = folder
        self.key = None
        self.hashes = []

    def __call__(self, i, name, j, seed, obs, one, y, raw, test, tables, cuts):
        if self.key != (i, name):
            t = f.SCHEDULES.index(name)
            if t == 0:
                assert len(self.hashes) == i
                self.data = direct.panel(5336 + i, self.folder)
                self.hashes.append(self.data[-1])
            self.key = i, name
            self.ix = obs[0]
            updated = direct.predict(self.data, t, obs)[0]
            self.study.predictor = partial(
                local.forecast, replacement=torch.from_numpy(updated)
            )
        for a, b in zip(obs[0], self.ix, strict=True):
            np.testing.assert_array_equal(a, b)
        self.study(i, name, j, seed, obs, one, y, raw, test, tables, cuts)


@torch.no_grad()
def report(folder=direct.evidence.ROOT):
    old = direct.reference()
    ref = joint.prior_data()
    path = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    assert f.pred.sha(path) == local.split.CEILING
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    src = risk.load(False)
    assert src[-1] == old["test"] and old["train"] == ref["train"]
    study = joint.Study(restore(old), gates, src)
    observer = Observer(study, folder)
    replay = prior.Study(gates, observer=observer)
    prior.partial.report(observer=replay, source=src)
    assert len(replay.seen) == 80 and len(observer.hashes) == 4
    windows, error = joint.check(study, ref, json.loads(path.read_text()))
    for k, v in study.blocks.items():
        original = np.asarray(old["blocks"][k])[..., 0]
        error = max(error, float(abs(v[..., 6] - original).max()))
    assert error < 1e-12, error
    blocks = {k: v.tolist() for k, v in study.blocks.items()}
    summary = prior.summarize(blocks, NAMES)
    losses = {
        name: int(
            sum((np.array(v)[1:, :, j, 0] < -1e-12).sum() for v in windows.values())
        )
        for j, name in enumerate(ref["arms"])
    }
    summary["pass"] = summary["pass"] and not any(losses.values())
    return {
        "run": 5341,
        "registration": direct.REG,
        "sources": [direct.LOCK, joint.bound.LOCK, local.split.CEILING],
        "hashes": observer.hashes,
        "train": ref["train"],
        "test": src[-1],
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": local.base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "blocks": blocks,
        "windows": direct.WINDOWS,
        "windowMethods": ["duration", "prior"],
        "gains": windows,
        "losses": losses,
        "error": error,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
