"""R971. Restore the original forecast when local observations support the record."""

import numpy as np
import rtm_retention_likelihood as study
import rtm_retention_stable as stable
import torch

trial, prior, b = study.trial, study.prior, study.b
score = prior.score
DIGEST = "15b03fa0029852d0101bc48155670346cea2e6dd8c2d561c3b25c321bd1e0262"


def windows(z):
    assert z.shape[-2] == 2 and np.isfinite(z).all() and z.min() > 0
    e = np.log(z[..., 1, :]) - np.log(z[..., 0, :])
    tail = np.pad(e, [(0, 0)] * (e.ndim - 1) + [(3, 0)])
    recent = np.lib.stride_tricks.sliding_window_view(tail, 4, axis=-1).sum(-1)
    return e, recent, e.cumsum(-1)


def evaluate(z, pair, phase, y, reference):
    current, recent, cumulative = windows(z)
    mask = recent < -1e-12
    a = prior.split.combine(pair, 0)
    stable_mass, rule_mass, _ = np.moveaxis(pair[1].sum(-1), -1, 0)
    shift = (prior.split.combine(pair, 2) - a) * stable.ratio(stable_mass, rule_mass)
    np.testing.assert_allclose(reference[..., 1, :], a, atol=1e-10, rtol=0)
    main = a + shift * mask
    controls = {
        "apply": a,
        "always": a + shift,
        "current": a + shift * (current < -1e-12),
        "cumulative": a + shift * (cumulative < -1e-12),
        "opposite": a + shift * (~mask),
    }
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )
    effects = {}
    for k, p in controls.items():
        gain = (p - y) ** 2 - (main - y) ** 2
        record = score.contrasts(gain, phase, indices)
        for j, n in ((3, "ruleReturn"), (4, "faultReturn")):
            m = phase == j
            record[n + "First4"] = score.describe(
                gain, m & (m.cumsum(-1) <= 4), indices
            )
        effects[k] = record
    passed = all(
        score.uniform(effects[k]["all"]) and effects[k]["all"]["gain"] >= 0.0005
        for k in ("apply", "always")
    )
    passed = (
        passed
        and effects["apply"]["rule"]["bounds"][0] > 0
        and all(
            effects["apply"][k]["gain"] >= 0
            for k in ("fault", "ruleReturn", "faultReturn")
        )
    )
    optimal, gap = stable.iso.solve(-recent.ravel(), shift.ravel(), (y - a).ravel())
    best = a + shift * optimal.reshape(y.shape)
    upper = float(((y - a) ** 2 - (y - best) ** 2).mean()) + gap
    assert upper + 1e-12 >= max(0.0, effects["apply"]["all"]["gain"])
    return {
        "pass": passed,
        "vsControls": effects,
        "upper": upper,
        "gap": gap,
        "belowMargin": upper < 0.0005,
        "fractionDiscounted": [float(mask[phase == k].mean()) for k in range(5)],
    }


def report():
    doc = b.fresh.read(study.archive)
    assert trial.trial.digest(doc) == DIGEST and doc["joint"] == prior.DIGEST
    key, inputs = prior.load_data()
    assert doc["source"] == key
    entries, check = trial.load()
    assert key == check
    groups = []
    for v in trial.versions:
        if (v - 949) % 8 < 4:
            groups.append(
                np.stack(
                    [
                        np.asarray(doc["z"][str(j)])[entries[str(j)]["matched"]]
                        for j in (v, v + 4)
                    ],
                    axis=1,
                )
            )
    z = np.asarray(groups).reshape(2, 4, 8, 2, 2, 64)
    return {
        "run": 971,
        "newTargets": 0,
        "inputs": DIGEST,
        "commitment": key,
        **evaluate(z, *inputs),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
