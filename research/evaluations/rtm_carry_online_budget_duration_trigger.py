"""R5344. Apply the duration interval only after a post-check observation."""

import json

import numpy as np
import rtm_carry_online_budget_duration_interval as interval
import torch

from research.runtime.rtm_duration_trigger import gate

internal, direct, local, joint, prior, risk, f = (
    interval.internal,
    interval.direct,
    interval.local,
    interval.joint,
    interval.prior,
    interval.risk,
    interval.f,
)
REG = "cf2e81acbea2aaf38fab1119fd464251c1cadd3c"
LOCK = "d85ea2ebf3754a95b79fe7a34beca1eaad019de74ff97c213f566a6515737605"
NAMES = (
    "trigger",
    *interval.NAMES[1:16],
    "triggerF",
    "triggerUpdate",
    "update",
    "always",
    "beforeOnly",
)
DETAIL = ("trigger", "prior", "unbounded", "always", "beforeOnly")


class Study(interval.Study):
    def transform(self, obs, pred):
        clipped = super().transform(obs, pred)
        phase = obs[3][:, 1:4]
        out = np.empty((3, len(NAMES) + 1, len(phase)), dtype=pred.dtype)
        out[:, :14] = gate(phase, pred[:, :14], clipped[:, :14])
        out[:, 14:16] = clipped[:, 14:16]
        out[:, 16] = gate(phase, pred[:, 13], clipped[:, 16])
        out[:, 17] = gate(phase, clipped[:, 18], clipped[:, 17])
        out[:, 18] = clipped[:, 18]
        out[:, 19] = clipped[:, 0]
        out[:, 20] = gate(phase, clipped[:, 0], pred[:, 0])
        out[:, 21] = gate(phase, pred[:, 14], clipped[:, 19])
        return out

    def details(self, pred, first, target):
        detail = (first - target) ** 2 - (pred[:, [0, 8, 14, 19, 20]] - target) ** 2
        np.testing.assert_array_equal(
            detail[:, 0] + detail[:, 4], detail[:, 2] + detail[:, 3]
        )
        return detail


def check(study, windows, previous):
    err = 0.0
    for k, v in study.blocks.items():
        w = np.asarray(windows[k])
        saved = np.asarray(previous["blocks"][k])
        common = [6, 8, 9, 10, 11, 12, 13, 14, 15, 18]
        old = np.asarray(previous["gains"][k])
        for x, y in [
            (v[..., common], saved[..., common]),
            (v[..., 19], saved[..., 0]),
            (v[..., 0] + v[..., 20], v[..., 14] + v[..., 19]),
            (w[..., 3], old[..., 0]),
            (w[..., 2], old[..., 2]),
            (w[..., 0] + w[..., 4], w[..., 2] + w[..., 3]),
            (w[0], v.mean(0)[..., [0, 8, 14, 19, 20]]),
        ]:
            err = max(err, float(abs(x - y).max()))
    assert err < 1e-12, err
    return err


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5342-duration-interval.json"):
    assert f.pred.sha(path) == LOCK
    previous = json.loads(path.read_text())
    old = direct.reference()
    ref = joint.prior_data()
    ceiling = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    assert f.pred.sha(ceiling) == local.split.CEILING
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    src = risk.load(False)
    assert src[-1] == old["test"] == previous["test"]
    study = Study(internal.restore(old), gates, src, direct.evidence.ROOT)
    replay = prior.Study(gates, observer=study.reader)
    prior.partial.report(observer=replay, source=src)
    assert len(replay.seen) == 80 and study.reader.hashes == previous["hashes"]
    windows, error = joint.check(study, ref, json.loads(ceiling.read_text()))
    error = max(error, check(study, windows, previous))
    blocks = {k: v.tolist() for k, v in study.blocks.items()}
    summary = prior.summarize(blocks, NAMES)
    assert (
        len(NAMES) == 21
        and sum(len(g) for row in summary["results"].values() for g in row.values())
        == 320
    )
    losses = {
        name: int(
            sum((np.array(v)[1:, :, j, 0] < -1e-12).sum() for v in windows.values())
        )
        for j, name in enumerate(ref["arms"])
    }
    summary["pass"] = summary["pass"] and not any(losses.values())
    return {
        "run": 5344,
        "registration": REG,
        "sources": [LOCK, direct.LOCK, joint.bound.LOCK, local.split.CEILING],
        "hashes": study.reader.hashes,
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
        "windowMethods": DETAIL,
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
