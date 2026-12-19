"""R1303-04. Preserve learned odds ratios while controlling the marginal rule prior."""

import numpy as np
import rtm_trust_execution_read as study
import torch

lib, b, digest = study.pairs.lib, study.b, study.digest
PATH = lib.score.root / "rtm-autoresearch-1304-margins.json.gz"
LOCK = "fadd874cf549fa3f78f59d10ddd363e1ae828e1cc0fe9c44cdf123f40b6abc1f"
PRIMARY = "fixed_AB_linked"


def balance(t, p):
    assert t.shape == (len(p), len(p)) and min(t.min(), p.min()) > 0
    assert abs(p.sum() - 1) < 1e-12 and abs(t.sum(1) - 1).max() < 1e-12
    s = t.copy()
    for i in range(10000):
        s *= p / (p @ s)
        s /= s.sum(1, keepdims=True)
        err = abs((p @ s) / p - 1).max()
        if err < 1e-12:
            break
    else:
        raise ArithmeticError("margins did not converge")
    delta = np.log(s) - np.log(t)
    contrast = abs(delta - delta[:1] - delta[:, :1] + delta[0, 0]).max()
    assert contrast < 1e-10
    return s, {
        "steps": i + 1,
        "error": float(err),
        "logOddsError": float(contrast),
        "beforeTV": float(abs(p @ t - p).sum() / 2),
        "dependenceTV": float(p @ abs(s - p).sum(1) / 2),
    }


def prepare():
    old = b.fresh.read(lib.PATH)
    new = b.fresh.read(study.pairs.PATH)
    assert (
        digest(old) == study.pairs.parent.read.LOCK == new["source"]
        and digest(new) == study.LOCK
    )
    prior = np.asarray(old["prior"])
    results = {}
    diagnostics = {}
    for mode, first, second in [
        ("none", old["a"], old["likelihood"]),
        ("AB", new["original"], new["temporary"]),
    ]:
        learned, _ = lib.learn(np.asarray(first), np.asarray(second), prior)
        for key in ["linked", "strong", "shuffled"]:
            t = learned[key]
            if key != "shuffled":
                np.testing.assert_allclose(
                    t, new["tables"][mode][key], atol=1e-12, rtol=0
                )
            suffix = mode + "_" + key
            results["raw_" + suffix] = t
            results["fixed_" + suffix], diagnostics[suffix] = balance(t, prior)
        np.testing.assert_allclose(
            balance(learned["pooled"], prior)[0], learned["frozen"], rtol=0, atol=1e-12
        )
    forecasts = {k: [] for k in results}
    for _, (a, p, rows, ledger, h) in lib.replay.cases(range(20)):
        np.testing.assert_allclose(p, prior, atol=1e-12, rtol=0)
        for k, t in results.items():
            v = study.joint.infer(a, t, rows, ledger, h, True)
            forecasts[k].append(v[..., 1].sum(-1).clip(0, 1).tolist())
    assert all(np.shape(x) == (192, 64) for x in forecasts.values())
    earlier = b.fresh.read(study.PATH)
    prev = b.fresh.read(study.joint.PATH)
    assert (
        digest(earlier) == LOCK
        and digest(prev)
        == "d562676b61a27125ac3458468ee7c06c1a1da5ee7fc397bacf86b87de81459c9"
    )
    for key in ("linked", "strong"):
        target = np.array(prev["states"]["joint_" + key])[..., 1].sum(-1)
        np.testing.assert_allclose(
            forecasts["raw_none_" + key], target, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            forecasts["raw_AB_" + key],
            earlier["forecasts"]["exec_AB_" + key + "_joint"],
            rtol=0,
            atol=1e-12,
        )
    return {
        "run": 1304,
        "source": LOCK,
        "diagnostics": diagnostics,
        "matrices": {k: v.tolist() for k, v in results.items()},
        "forecasts": forecasts,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, data)
    assert b.fresh.read(PATH) == data
    print(digest(data), data["diagnostics"])
