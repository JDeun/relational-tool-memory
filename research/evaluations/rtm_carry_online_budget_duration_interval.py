"""R5342. Bound trust in a correction using two duration forecasts."""

import json

import numpy as np
import rtm_carry_online_budget_duration_internal as internal
import torch

from research.runtime.rtm_duration_interval import DurationInterval

direct, local, joint, prior, risk, f = (
    internal.direct,
    internal.local,
    internal.joint,
    internal.prior,
    internal.risk,
    internal.f,
)
REG = "35a13a112d9dbf819b4bbb8dc27b3d190447e6a3"
NAMES = (
    "bounded",
    *internal.NAMES[1:],
    "unbounded",
    "minimax",
    "boundedF",
    "boundedUpdate",
    "update",
)
DETAIL = ("bounded", "prior", "unbounded", "minimum", "changed", "reverted", "minimax")


def project(band, pred, updated):
    assert pred.shape == (3, 15, len(updated))
    np.testing.assert_allclose(
        pred[:, 11], np.broadcast_to(band.first, pred[:, 11].shape), atol=1e-12, rtol=0
    )
    out = np.empty((3, len(NAMES) + 1, len(updated)), dtype=pred.dtype)
    out[:, :14] = pred[:, :14]
    out[:, 14] = pred[:, 0]
    out[:, 15] = band.minimax
    out[:, 16] = band.project(pred[:, 13])
    out[:, 17] = band.project(updated)
    out[:, 18] = updated
    out[:, 19] = band.project(pred[:, 14])
    for j in (0, 1, 2, 3, 4, 5, 7):
        out[:, j] = band.project(pred[:, j])
    return out


class Study(joint.Study):
    def __init__(self, models, gates, src, folder):
        super().__init__(models, gates, src)
        self.reader = internal.Observer(self, folder)
        self.key = None

    def forecasts(self, i, name, obs, raw):
        if self.key != (i, name):
            self.key = i, name
            t = f.SCHEDULES.index(name)
            h, b, q = obs[0]
            estimates = self.reader.data[0][:, 1, t][:, h, b, q]
            self.band = DurationInterval(obs[3][:, 8], estimates)
            self.update = direct.predict(self.reader.data, t, obs)[0]
        pred = super().forecasts(i, name, obs, raw)
        return self.transform(obs, pred)

    def transform(self, obs, pred):
        return project(self.band, pred, self.update)

    def details(self, pred, first, target):
        actual = super().details(pred, first, target)
        clipped, original = pred[:, 0], pred[:, 14]
        minimum = self.band.minimum_gain(clipped)
        assert minimum.min() >= -1e-12
        np.testing.assert_allclose(
            self.band.minimum_gain(self.band.minimax),
            (self.band.minimax - first) ** 2,
            atol=1e-12,
            rtol=0,
        )
        assert (minimum <= (self.band.minimax - first) ** 2 + 1e-12).all()
        changed = abs(clipped - original) > 1e-12
        reverted = changed & (abs(clipped - first) <= 1e-12)
        extra = np.stack(
            [
                (first - target) ** 2 - (original - target) ** 2,
                minimum,
                changed,
                reverted,
                (first - target) ** 2 - (pred[:, 15] - target) ** 2,
            ],
            axis=1,
        )
        return np.concatenate([actual, extra], axis=1)


def references(first, second):
    a, b = [json.loads(p.read_text()) for p in (first, second)]
    assert a["run"] == 5340 and b["run"] == 5341
    assert a["registration"] == b["registration"] == direct.REG
    assert a["previous"] == b["sources"][0] == direct.LOCK
    assert a["test"]["hashes"] == b["hashes"]
    return a["test"], b


@torch.no_grad()
def report(
    first=f.ROOT / "rtm-autoresearch-5340-duration-reweight.json",
    second=f.ROOT / "rtm-autoresearch-5341-duration-internal.json",
    folder=direct.evidence.ROOT,
):
    baseline, previous = references(first, second)
    old = direct.reference()
    ref = joint.prior_data()
    path = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    assert f.pred.sha(path) == local.split.CEILING
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    src = risk.load(False)
    assert src[-1] == old["test"] == baseline["source"] == previous["test"]
    study = Study(internal.restore(old), gates, src, folder)
    replay = prior.Study(gates, observer=study.reader)
    prior.partial.report(observer=replay, source=src)
    assert len(replay.seen) == 80 and study.reader.hashes == previous["hashes"]
    windows, error = joint.check(study, ref, json.loads(path.read_text()))
    for k, v in study.blocks.items():
        w = np.array(windows[k])
        for x, y in [
            (v[..., 6], np.asarray(old["blocks"][k])[..., 0]),
            (v[..., 14], np.asarray(previous["blocks"][k])[..., 0]),
            (v[..., 18], np.asarray(baseline["blocks"][k])[:, None, None, 0]),
            (w[..., 2], np.asarray(previous["gains"][k])[..., 0]),
            (w[0, ..., 6], v[..., 15].mean(0)),
        ]:
            error = max(error, float(abs(x - y).max()))
        assert (w[..., 3] >= -1e-12).all() and (w[..., 5] <= w[..., 4] + 1e-12).all()
    assert error < 1e-12, error
    blocks = {k: v.tolist() for k, v in study.blocks.items()}
    summary = prior.summarize(blocks, NAMES)
    assert (
        len(NAMES) == 19
        and sum(len(g) for row in summary["results"].values() for g in row.values())
        == 288
    )
    losses = {
        name: int(
            sum((np.array(v)[1:, :, j, 0] < -1e-12).sum() for v in windows.values())
        )
        for j, name in enumerate(ref["arms"])
    }
    summary["pass"] = summary["pass"] and not any(losses.values())
    return {
        "run": 5342,
        "registration": REG,
        "sources": [
            f.pred.sha(first),
            f.pred.sha(second),
            direct.LOCK,
            joint.bound.LOCK,
            local.split.CEILING,
        ],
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
