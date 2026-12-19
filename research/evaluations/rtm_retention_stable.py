"""R970. Use competing cause evidence to temper only the unchanged hypothesis."""

import numpy as np
import rtm_monotone_limit as iso
import rtm_retention_split_score as prior
import torch

score = prior.score


def ratio(stable, rule):
    denom = stable + rule
    return np.divide(rule, denom, out=np.zeros_like(rule), where=denom > 0)


def evaluate(pair, phase, y, reference):
    apply = prior.split.combine(pair, 0)
    shift = prior.split.combine(pair, 2) - apply
    stable, rule, _ = np.moveaxis(pair[1].sum(-1), -1, 0)
    np.testing.assert_allclose(rule, reference[..., 2, :], atol=1e-10, rtol=0)
    fraction = ratio(stable, rule)
    main = apply + fraction * shift
    assert main.min() >= -1e-12 and main.max() <= 1 + 1e-12
    controls = {
        "apply": apply,
        "soft": reference[..., 3, :],
        "stableTimesQ": apply + rule * shift,
        "replaceRule": prior.split.combine(pair, 4),
    }
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )
    effects = {
        k: score.contrasts((c - y) ** 2 - (main - y) ** 2, phase, indices)
        for k, c in controls.items()
    }
    opt, gap = iso.solve(fraction.ravel(), shift.ravel(), (y - apply).ravel())
    best = apply + shift * opt.reshape(y.shape)
    upper = float(((apply - y) ** 2 - (best - y) ** 2).mean()) + gap
    assert upper + 1e-12 >= max(0.0, effects["apply"]["all"]["gain"])
    passed = all(
        score.uniform(effects[k]["all"]) and effects[k]["all"]["gain"] >= 0.0005
        for k in ("apply", "soft")
    )
    passed = (
        passed
        and effects["apply"]["rule"]["bounds"][0] > 0
        and all(
            effects["apply"][k]["gain"] >= 0
            for k in ("fault", "ruleReturn", "faultReturn")
        )
    )
    return {
        "pass": passed,
        "upper": upper,
        "certificateGap": gap,
        "belowMargin": upper < 0.0005,
        "vsControls": effects,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    key, inputs = prior.load_data()
    prior.b.decoder.print_report(
        {
            "run": 970,
            "commitment": key,
            "newTargets": 0,
            "inputs": prior.DIGEST,
            **evaluate(*inputs),
        }
    )
