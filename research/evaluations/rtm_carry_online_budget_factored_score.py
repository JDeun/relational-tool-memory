"""R5348. Evaluate distinct duration and verification gains on stored Qwen and Gemma reads."""

import json

import numpy as np
import rtm_carry_online_budget_duration_internal as internal
import rtm_carry_online_budget_factored_fit as fit
import torch

from research.runtime.rtm_factored_trust import MODES, FactoredTrust

direct, local, joint, prior, risk, f = (
    fit.direct,
    fit.local,
    fit.joint,
    fit.prior,
    fit.risk,
    fit.f,
)
LOCK = "e60dbfa7ca2f73c3bbacac750cf20afa37523ff5acaab19cbc9841c796a1fdd1"
CONTROLS = ("tied", "noDuration", "noInteraction", "noOrder")
NAMES = ("factored", *internal.NAMES[1:], *CONTROLS, "update", "mixture", "duration")
DETAIL = (
    "factored",
    "prior",
    "off",
    "tied",
    "noDuration",
    "noInteraction",
    "noOrder",
    "duration",
)


def restore(learned):
    layers = {}
    for mode in MODES:
        layers[mode] = []
        for s, t in zip(learned["stats"], learned["tables"][mode], strict=True):
            value, _, _ = fit.solve(np.asarray(s), mode)
            np.testing.assert_allclose(value, t, atol=1e-10, rtol=0)
            layers[mode].append(FactoredTrust(np.asarray(t)))
    return layers


def forecast(layers, gates, obs, raw, effects, updates, previous):
    shared, fixed = map(torch.from_numpy, (obs[3], obs[5]))
    k = local.indices(shared, fixed)
    z = torch.from_numpy(raw)
    a = z[:, 1]
    p = gates[1](prior.context(shared), a)
    args = k, p, fixed, *effects
    d = [local.center(a, z[:, j]) for j in (0, 2, 4, 1, 8, 3, 9)]
    own = [model(*args, d[j]) for j, model in enumerate(layers["full"])]
    off, linear, left, right, same = [
        layers["full"][0](*args, d[r]) for r in (3, 4, 5, 6, 1)
    ]
    controls = [layers[m][0](*args, d[0]) for m in CONTROLS]
    original = layers["previous"][0](*args, d[0])
    torch.testing.assert_close(
        original, torch.from_numpy(previous[:, 6]), atol=1e-10, rtol=0
    )
    result = np.empty((3, len(NAMES) + 1, len(k)))
    result[:, :14] = previous[:, :14]
    result[:, [0, 1, 2, 3, 4, 5, 7]] = torch.stack(
        [*own, off, linear, left, same], 1
    ).numpy()
    result[:, 14:18] = torch.stack(controls, 1).numpy()
    result[:, 18:20] = updates
    result[:, 20] = previous[:, 0]
    result[:, 21] = right.numpy()
    assert result.min() >= -1e-12 and result.max() <= 1 + 1e-12
    return result


class Study(joint.Study):
    def __init__(self, models, gates, src, layers):
        super().__init__(models, gates, src)
        self.reader = internal.Observer(self, direct.evidence.ROOT)
        self.layers = layers
        self.key = None

    def forecasts(self, i, name, obs, raw):
        if self.key != (i, name):
            self.key = i, name
            t = f.SCHEDULES.index(name)
            self.effects = fit.axes(self.reader.data, t, obs)
            self.updates = direct.predict(self.reader.data, t, obs)[[0, 7]]
        previous = super().forecasts(i, name, obs, raw)
        return forecast(
            self.layers, self.gates, obs, raw, self.effects, self.updates, previous
        )

    def details(self, pred, first, target):
        cols = [NAMES.index(m) for m in DETAIL]
        return (first - target) ** 2 - (pred[:, cols] - target) ** 2


def compare(study, windows, old, test, previous):
    err = 0.0
    for key, v in study.blocks.items():
        w = np.asarray(windows[key])
        for a, b in [
            (v[..., 6], np.asarray(old["blocks"][key])[..., 0]),
            (v[..., 20], np.asarray(previous["blocks"][key])[..., 0]),
            (v[..., 18:20], np.asarray(test["blocks"][key])[:, None, None, [0, 7]]),
            (w[..., -1], np.asarray(previous["gains"][key])[..., 0]),
            (w[0], v.mean(0)[..., [NAMES.index(m) for m in DETAIL]]),
        ]:
            err = max(err, float(abs(a - b).max()))
    assert err < 1e-12, err
    return err


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5347-factored-fit.json"):
    assert f.pred.sha(path) == LOCK
    learned = json.loads(path.read_text())
    assert learned["registration"] == fit.REG
    old = direct.reference()
    ref = joint.prior_data()
    ceiling = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    assert f.pred.sha(ceiling) == local.split.CEILING
    links = [
        f.ROOT / ("rtm-autoresearch-" + n + ".json")
        for n in ("5340-duration-reweight", "5341-duration-internal")
    ]
    locks = [f.pred.sha(p) for p in links]
    assert locks == [
        "1ab2687eae14a15c1dfb2868e9122f84eb347b76c9afd1903d8bf4b13f18ba73",
        "734e2fd0b62b66c8e738cfbd080fdd0a5727443a5c32952a081289a63883d2b5",
    ]
    first, previous = [json.loads(p.read_text()) for p in links]
    assert (
        first["train"]["hashes"] == learned["inputs"]
        and learned["train"] == ref["train"]
    )
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    src = risk.load(False)
    assert src[-1] == old["test"] == previous["test"]
    study = Study(internal.restore(old), gates, src, restore(learned))
    replay = prior.Study(gates, observer=study.reader)
    prior.partial.report(observer=replay, source=src)
    assert len(replay.seen) == 80 and study.reader.hashes == previous["hashes"]
    windows, error = joint.check(study, ref, json.loads(ceiling.read_text()))
    error = max(error, compare(study, windows, old, first["test"], previous))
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
        "run": 5348,
        "registration": fit.REG,
        "sources": [LOCK, *locks, direct.LOCK, joint.bound.LOCK, local.split.CEILING],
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
