"""R3211–3212. Lock the signed-panel loss differences separately from scoring."""

import numpy as np
import rtm_carry_online_current_second_competition as trial
import torch

model = trial.fit.model
SCORES = "09b2e9e6623d525538f6524c630ed98ab07b7f1e8b8bba09062f6862fb329211"
PATH = trial.fit.PATH.with_name("rtm-autoresearch-3212-second-loss.npz")
PHASES = trial.study.trial.score.TARGETS


def build():
    out = {}
    raw = trial.load(SCORES)
    for i, (n, batch) in enumerate(trial.study.batches()):
        assert n == trial.study.data.RUNS[i]
        doc, steps, _, _, first, one, y, masks = batch
        assert (first < 4).all()
        last = doc["pairs"][:, :, :, 5]
        diff = (one - y[:, None, :]) ** 2 - (last - y[:, None, :]) ** 2
        assert not np.where(np.arange(64) < steps[:, 5, None, None] + 2, diff, 0).any()
        g = doc["grid"][:, :, :, 5]
        blind = doc["blind"][:, :, :, 5]
        z = trial.priority(g, blind, {k: v[i] for k, v in raw.items()})
        for key, v in (
            ("score", z),
            ("gain", diff),
            ("masks", np.stack([masks[k] for k in PHASES])),
        ):
            out.setdefault(key, []).append(v)
        print(n, flush=True)
    return {
        **{k: np.stack(v) for k, v in out.items()},
        "source": np.array(SCORES),
        "trials": np.array(trial.study.data.RUNS),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, build())
