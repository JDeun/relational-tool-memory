"""After the seal, score hard answers under five equal-coverage policies."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_defer as study

BANK = "0393f1cc09f9a5fcdde985a00f37b399721f85b0f34ea5fdba7246f19c29b6d2"
OTHERS = (0, 1, 2, 4, 5, 6)


def intervals(gap):
    rng = np.random.default_rng(976407)
    n = gap.shape[1]
    ids = rng.integers(n, size=(4096, n))
    samples = np.empty((4096, 16, 3))
    for start in range(0, len(ids), 64):
        sl = slice(start, start + 64)
        samples[sl] = gap[:, ids[sl]].mean(2).transpose(1, 0, 2)
    minima = np.stack((samples[:, :4].min(1), samples[:, 4:].min(1)), axis=1)

    def limits(x):
        return np.moveaxis(np.quantile(x, [0.025, 0.975], axis=0), 0, -1)

    return limits(samples), limits(minima)


def evaluate(bank, frozen, layout_data):
    pred = frozen["pred"]
    keep = frozen["keep"]
    constant, flip, layout = layout_data
    number = layout.ravel()[frozen["index"]]
    ctx = number // 4
    kind = number // 2 % 2
    lang = number % 2
    actual = (bank["truth"][:, :, None, :] < 0) ^ np.array([False, True])[:, None]
    truth = np.where(kind == 0, actual == flip[ctx, 0], constant[ctx] == 0)
    right = pred == truth[:, None, :, None, :, :]
    successful = keep & right
    p = bank["prob"][..., 0, None, :]
    prior = (bank["old"][:, None, :] < 0) ^ np.array([False, True])[:, None]
    source = (prior[:, None, None, None, :, :] ^ (p > 0.5)) == actual[
        :, None, :, None, :, :
    ]

    def per_history(x):
        return x.sum(axis=-1).mean(axis=(-3, -1))

    def by_group(x):
        return np.stack(
            [
                per_history(x[..., mask]).mean(axis=-3)
                for mask in (kind == 0, kind == 1, lang == 0, lang == 1)
            ],
            axis=-1,
        )

    # Leave twins and orientations paired during both point estimates and inference.
    per = per_history(successful)
    common = per_history(keep[4, 3] & right)
    answered = per_history(keep & source).mean(2)
    deferred = per_history(~keep & source).mean(2)
    total = per.mean(2)
    coverage = by_group(keep)
    correct = by_group(successful)
    for first in (0, 2):
        np.testing.assert_allclose(
            coverage[..., first : first + 2].sum(-1), 24, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            correct[..., first : first + 2].sum(-1), total, rtol=0, atol=1e-12
        )
    for x in (total, common, answered, deferred):
        np.testing.assert_array_equal(x[..., :2], x[..., 2:])
    contrast = np.vstack(
        (per[:4, 3, ..., 1], per[4, list(OTHERS), ..., 1], common[list(OTHERS), ..., 1])
    )
    gap = per[4, 3, ..., 1] - contrast
    delta = gap.mean(1)
    ci, worst = intervals(gap)
    improved = bool(worst[0, 1, 0] > 0 and np.all(delta[:4] >= 0))
    internal = bool(improved and worst[1, 1, 0] > 0 and np.all(delta[4:] >= 0))
    return {
        "hits": total,
        "common": common.mean(1),
        "coverage": coverage,
        "correct": correct,
        "retainedSource": answered,
        "deferredSource": deferred,
        "delta": delta,
        "ci": ci,
        "minCI": worst,
        "improved": improved,
        "internal": internal,
    }


def report(folder, digest, prior, verify):
    from rtm_repair_memodaydory_defercheck import verify as verify_masks

    path = folder / "seal.json"
    frozen = io.load(path, digest)
    meta = json.loads(path.read_text())
    if (
        meta["sources"] != [BANK, study.PAIR]
        or meta["registration"] != study.REG
        or meta["arms"] != list(study.ARMS)
        or meta["rules"] != list(study.RULES)
        or meta["seeds"] != [976404, 976405, 976406]
    ):
        raise ValueError("Different experiment")
    raw = io.load(prior / "pair.json", study.PAIR)
    measurements = folder / "measure.json"
    bank = io.load(measurements, BANK)
    n = len(bank["old"])
    if n != 512 or json.loads(measurements.read_text())["registration"] != study.REG:
        raise ValueError("Wrong SQL bank")
    verify_masks(bank, raw["scores"], frozen)
    if verify:
        from rtm_repair_memodaycopyplan_data import read
        from rtm_repair_memodaycopyplan_replay import replay
        from rtm_repair_memodaydory_deferaudit import audit

        replay(bank, read(9668), 976401)
        saved = json.loads((folder / "scores.json").read_text())
        if (
            saved["seal"] != digest
            or saved["rules"] != meta["rules"]
            or saved["arms"] != meta["arms"]
        ):
            raise ValueError("Different score card")
        return {
            "transcriptVerified": True,
            "probeCount": bank["reply"].size,
            **audit(
                bank, frozen["index"], frozen["pred"], frozen["keep"], saved["metrics"]
            ),
        }
    from rtm_repair_memodaydory_pair import design

    scores = evaluate(bank, frozen, design())
    return {
        "seal": digest,
        "arms": study.ARMS,
        "rules": study.RULES,
        "bootstrap": 976407,
        "layout": "Rule, arm, copy, phase. Hit counts per 24 answered. Source per 24 answered and 8 deferred. Coverage and correct split by conflict, invariant, English, Korean. Common uses RTM weighted set. Delta at stale phase is weighted RTM minus contrast per copy. minCI groups rules and remaining contrasts. Conditional on fixed language cases.",
        "contrasts": [[r, "rtm"] for r in study.RULES[:4]]
        + [[rule, study.ARMS[i]] for rule in ("weighted", "common") for i in OTHERS],
        "metrics": {k: np.asarray(x).tolist() for k, x in scores.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["score", "verify"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    parser.add_argument("prior", type=Path)
    a = parser.parse_args()
    print(
        json.dumps(
            report(a.folder, a.digest, a.prior, a.step == "verify"),
            sort_keys=True,
            allow_nan=False,
        )
    )
