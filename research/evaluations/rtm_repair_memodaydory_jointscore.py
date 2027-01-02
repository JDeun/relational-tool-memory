"""Source, answer, and cost comparisons on fully sealed joint-action transcripts."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_joint as archive
import rtm_repair_memodaydory_jointcheck as replay
import rtm_repair_memodaydory_jointproof as proof
from rtm_repair_memodaydory_sentinelscore import endpoints, join

DIGEST = "492a1d78bfe889e5333fadeb4dbd9f0971a5920118fd62e454cdd4facef55443"


def intervals(gap):
    rng = np.random.default_rng(976706)
    n = len(gap)
    samples = np.vstack(
        [gap[rng.integers(n, size=(128, n))].mean(1) for _ in range(32)]
    )
    bounds = [0.025, 0.975]
    return np.quantile(samples, bounds, axis=0).T, np.quantile(samples.min(1), bounds)


def evaluate(bank, scores, yes):
    right = bank["pred"] == bank["truth"][:, None, :, None, None, None, :]
    np.testing.assert_array_equal(right[:, :, :, :2], right[:, :, :, 2:])
    per = right.sum(-1).mean(2)
    hits = per.mean(0).transpose(3, 2, 0, 1)
    stale = per[:, :, 1]
    means = stale.mean((1, 2))
    gaps = means[:, 3:] - means[:, :3]
    delta = hits[3, :, :, 1] - hits[0, :, :, 1]
    ci, min_ci = intervals(gaps)
    controls = (bank["site"][:, :, :, 1] >= 32).sum(-1).mean((0, 1, 2)).T
    us = bank["ns"][:, :, :, 1].reshape(-1, 4, 2) / 1000
    answer, slope = join(hits, scores, yes)
    return {
        "hits": hits.tolist(),
        "meanStale": means.mean(0).tolist(),
        "gap": gaps.mean(0).tolist(),
        "paired95": ci.tolist(),
        "minimum95": min_ci.tolist(),
        "vsSource": delta.tolist(),
        "byEnvironment": delta.mean(1).tolist(),
        "consistent": bool((delta.mean(1) >= 0).all()),
        "retain": bool((delta.mean(1) >= 0).all() and min_ci[0] > 0),
        "answers": answer.tolist(),
        "meanAnswers": answer[..., 1].mean((2, 3)).tolist(),
        "slope": slope.tolist(),
        "controlReads": controls.tolist(),
        "observedPrior": bank["prior"].mean(0).tolist(),
        "perArmStale": len(us),
        "wallQuantilesUs": np.quantile(
            us[..., 0], [0.05, 0.5, 0.95], axis=0
        ).T.tolist(),
        "meanWallUs": us[..., 0].mean(0).tolist(),
        "meanCpuUs": us[..., 1].mean(0).tolist(),
    }


def independent(bank, report, by_type):
    # Redraw the calibration tape as bits, independently of the production builder.
    rng = np.random.default_rng(976704)
    world, coin = rng.integers(2, size=(2, 512, 8))
    probes = np.stack((world, coin, 1 - world), axis=1)
    t = rng.integers(32, size=(512, 8, 3)).min(-1) < (1 + 11 * world)
    p = rng.integers(32, size=(512, 1, 8, 3)).min(-1) < (1 + 11 * probes)
    episodes = bank["episodes"]
    np.testing.assert_array_equal(
        episodes[..., 0], np.repeat(t[:, None], 3, axis=1), strict=True
    )
    np.testing.assert_array_equal(episodes[..., 1], p, strict=True)
    np.testing.assert_array_equal(bank["prior"], 8 - (p ^ t[:, None]).sum(-1))

    reference = []
    for arm in range(4):
        pred = bank["pred"][..., arm, :]
        good = pred == bank["truth"][:, None, :, None, None, :]
        reference.append(good.sum(-1).mean((0, 2)).transpose(2, 0, 1))
    ref = np.stack(reference)
    np.testing.assert_array_equal(ref, report["hits"])
    C, I = np.asarray(by_type, dtype=float).T
    answers = (
        np.multiply.outer((C - 16) / 32, ref)
        + (32 - C + I)[:, None, None, None, None] / 2
    )
    np.testing.assert_array_equal(answers, report["answers"])
    np.testing.assert_array_equal(answers[..., :2], answers[..., 2:])
    np.testing.assert_allclose(
        answers[..., 1].mean((2, 3)), report["meanAnswers"], rtol=0, atol=1e-12
    )

    good = bank["pred"][:, :, :, 1] == bank["truth"][:, None, :, None, None, :]
    counts = good.sum((1, 2, 3, 5))
    delta = counts[:, 3:] - counts[:, :3]
    rng = np.random.default_rng(976706)
    weights = np.array(
        [np.bincount(rng.integers(512, size=512), minlength=512) for _ in range(4096)]
    )
    distribution = (weights @ delta) / (18 * 512)
    for name, x in (("paired95", distribution), ("minimum95", distribution.min(1))):
        ordered = np.sort(x, axis=0)
        ends = [
            (5 * ordered[102] + 3 * ordered[103]) / 8,
            (3 * ordered[3992] + 5 * ordered[3993]) / 8,
        ]
        np.testing.assert_allclose(np.stack(ends, -1), report[name], atol=1e-12, rtol=0)
    expected = bool(
        report["minimum95"][0] > 0
        and (ref[3, :, :, 1].sum(1) >= ref[0, :, :, 1].sum(1)).all()
    )
    if report["retain"] != expected:
        raise ValueError("Changed retention decision")
    return {
        "calibration": True,
        "answerCrossing": True,
        "restoration": True,
        "weightedBootstrap": True,
        "retain": expected,
    }


def report(folder, prior, verify):
    bank, table = archive.load(folder, DIGEST)
    arms, scores, yes, by_type = endpoints(prior, archive.PAIRED)
    info = {
        "seal": DIGEST,
        "model": archive.PAIRED,
        "models": list(arms),
        "readers": archive.META["readers"],
        "links": archive.META["links"],
        "layout": "Hits per 32: reader, link, copy, phase. Answers prefix model. Quantiles p05/50/95 over all stale observations per reader, not independent histories.",
        **evaluate(bank, scores, yes),
    }
    if not verify:
        return info
    saved = json.loads((folder / "scores.json").read_text())
    if saved != info:
        raise ValueError("Changed joint report")
    return {
        "reproduced": True,
        "seal": DIGEST,
        "policy": proof.verify(table),
        "sqlite": replay.verify(bank, table),
        **independent(bank, saved, by_type),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["score", "verify"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("prior", type=Path)
    a = parser.parse_args()
    print(
        json.dumps(
            report(a.folder, a.prior, a.command == "verify"),
            sort_keys=True,
            allow_nan=False,
        )
    )
