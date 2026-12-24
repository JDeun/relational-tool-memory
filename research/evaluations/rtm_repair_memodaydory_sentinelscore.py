"""Score precommitted SQLite decisions crossed with sealed Dory endpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_sentinel as source
import rtm_repair_memodaydory_sentinelcheck as replay
import rtm_repair_memodaydory_sentinelmath as math

CAPTURE = "734003c780adbfe284acd035cda0cbeee14ce8e6f3faac4517eb9ce078746c7f"


def endpoints(folder, digest):
    # Both original primary scores and their separate verification precede this study.
    primary = json.loads((folder / "scores.json").read_text())
    check = json.loads((folder / "check.json").read_text())
    if not check.get("reproduced"):
        raise ValueError("Expected a verified primary scorecard")
    if digest == source.PAIRED:
        from rtm_repair_memodaydory_pair import ARMS, design
        from rtm_repair_memodaydory_paircheck import report

        verified = report(folder, digest)
        file = folder / "pair.json"
        constant, flip, layout = design()
        j = layout // 4
        yes = np.where(
            (layout % 4 < 2)[..., None],
            np.arange(2) == flip[j, 0, None],
            constant[j, None] == 0,
        )
    elif (folder / "boundwrite.json").is_file():
        from rtm_repair_memodaydory_boundwrite_prepare import TEST
        from rtm_repair_memodaydory_boundwrite_run import ARMS
        from rtm_repair_memodaydory_boundwrite_score import report
        from rtm_repair_memodaydory_mistake_prepare import targets

        verified = report(folder, digest, True)
        file = folder / "boundwrite.json"
        yes, _, _ = targets(TEST)
    elif (folder / "mistake.json").is_file():
        from rtm_repair_memodaydory_mistake_prepare import TEST, targets
        from rtm_repair_memodaydory_mistake_run import ARMS
        from rtm_repair_memodaydory_mistake_score import report

        verified = report(folder, digest, True)
        file = folder / "mistake.json"
        yes, _, _ = targets(TEST)
    elif (folder / "twostate.json").is_file():
        from rtm_repair_memodaydory_twostate_apply import ARMS
        from rtm_repair_memodaydory_twostate_score import report, targets

        verified = report(folder, digest, True)
        file = folder / "twostate.json"
        yes, _, _ = targets()
    else:
        from rtm_repair_memodaydory_focuspanel import design
        from rtm_repair_memodaydory_focusrun import ARMS
        from rtm_repair_memodaydory_focusscore import report

        verified = report(folder, digest, True)
        file = folder / "panel.json"
        codes, layout = design()
        code = codes[layout // 4]
        yes = np.where(
            (layout // 2 % 2 == code // 4)[..., None],
            np.arange(2) == code[..., None] % 2,
            (code[..., None] // 2) % 2 == 1,
        )
    if verified != check:
        raise ValueError("Primary verification mismatch")
    return ARMS, io.load(file, digest)["scores"], yes, primary["byType"]


def intervals(gaps):
    """Resample histories, preserving all twins, copy rates and methods."""
    rng = np.random.default_rng(976505)
    n = gaps.shape[1]
    trials = []
    for _ in range(64):
        draw = rng.integers(n, size=(64, n))
        trials.append(gaps[:, draw, :].mean(2))
    resampled = np.concatenate(trials, 1)
    return (
        np.quantile(resampled, [0.025, 0.975], axis=1).transpose(1, 2, 0),
        np.quantile(resampled.min(0), [0.025, 0.975], axis=0).T,
    )


def join(hits, scores, yes):
    # Cross each decision with all pairs, using both directions equally often.
    if yes.shape != (8, 4, 2) or scores.shape[1:] != yes.shape:
        raise ValueError("Expected 32 questions with both source choices")
    if not np.isfinite(scores).all() or yes.dtype != np.bool_:
        raise ValueError("Nonfinite margin or invalid target")
    selected = scores > 0
    right = (selected == yes).sum((1, 2, 3))
    wrong = (selected[..., ::-1] == yes).sum((1, 2, 3))
    answers = (
        np.multiply.outer(right, hits) + np.multiply.outer(wrong, 32 - hits)
    ) / 64
    return answers, (right - wrong) / 64


def timing(ns):
    # Only the middle copy condition, stale state. 2 twins per history.
    us = ns[:, 1, :, 1, :, :].reshape(-1, 5, 2) / 1000
    return {
        "perArm": len(us),
        "wallMeanUs": us[..., 0].mean(0).tolist(),
        "cpuMeanUs": us[..., 1].mean(0).tolist(),
        "wallQuantilesUs": np.quantile(
            us[..., 0], [0.05, 0.5, 0.95], axis=0
        ).T.tolist(),
    }


def evaluate(bank, scores, yes):
    p = bank["pred"]
    old = np.broadcast_to(
        bank["old"][:, None, None, None, None, :], (*p.shape[:4], 1, 32)
    )
    routed = np.concatenate((old, p), axis=4)
    right = routed == bank["truth"][:, None, :, None, None, :]
    np.testing.assert_array_equal(right[:, :, :, :2], right[:, :, :, 2:])
    counts = right.sum(-1)
    paired = counts.mean(2).transpose(3, 0, 1, 2)
    hits = paired.mean(1)
    gaps = paired[3, :, :, 1] - paired[:3, :, :, 1]
    delta = gaps.mean(1)
    ci, lower = intervals(gaps)
    conditional = bool(lower[1, 0] > 0 and np.all(delta >= 0))
    control_ok = bool(np.all(hits[4:, :, 1] >= hits[0, :, 1]))
    answers, slope = join(hits, scores, yes)
    stale = right[:, :, :, 1]
    return {
        "sourceHits": hits.tolist(),
        "twinHitsStale": counts[:, :, :, 1].mean(0).transpose(2, 0, 1).tolist(),
        "rescuedStale": (stale & ~stale[..., :1, :]).sum(-1).mean((0, 2)).T.tolist(),
        "harmedStale": (~stale & stale[..., :1, :]).sum(-1).mean((0, 2)).T.tolist(),
        "delta": delta.tolist(),
        "ci": ci.tolist(),
        "minimumCI": lower.tolist(),
        "conditional": conditional,
        "noControlHarm": control_ok,
        "unconditional": conditional and control_ok,
        "answers": answers.tolist(),
        "slope": slope.tolist(),
        "timingHalfStale": timing(bank["ns"]),
    }


def audit_bootstrap(bank, summary):
    """Rebuild primary contrasts with integer counts and bootstrap weights."""
    truth = bank["truth"][:, None]
    original = (bank["old"][:, None, :] == bank["truth"]).sum((1, 2))
    paths = bank["pred"][:, :, :, 1, :3]
    correct = np.stack(
        [(paths[..., j, :] == truth).sum((2, 3)) for j in range(3)], axis=1
    )
    comparisons = np.concatenate(
        (np.tile(original[:, None, None], (1, 1, 3)), correct[:, :2]), axis=1
    )
    gaps = (correct[:, 2:3] - comparisons).reshape(len(original), 9)
    rng = np.random.default_rng(976505)
    n = len(original)
    weights = np.stack(
        [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(4096)]
    )
    boot = (weights @ gaps).reshape(-1, 3, 3) / (2 * n)
    np.testing.assert_array_equal(gaps.mean(0).reshape(3, 3) / 2, summary["delta"])
    for key, values in (("ci", boot), ("minimumCI", boot.min(1))):
        ordered = np.sort(values, axis=0)
        # Linear interpolation at 102.375 and 3992.625 of 4096 draws.
        bounds = [
            (ordered[102] * 5 + ordered[103] * 3) / 8,
            (ordered[3992] * 3 + ordered[3993] * 5) / 8,
        ]
        np.testing.assert_allclose(
            np.stack(bounds, axis=-1), summary[key], atol=1e-12, rtol=0
        )
    np.testing.assert_allclose(
        np.subtract(summary["rescuedStale"], summary["harmedStale"]),
        np.subtract(np.array(summary["sourceHits"])[:, :, 1], original.mean() / 2),
        atol=0,
        rtol=0,
    )
    return {"seed": 976505, "replicates": 4096, "histories": n, "reproduced": True}


def report(folder, digest, panel, panel_sha, verify):
    if digest != CAPTURE:
        raise ValueError("Expected the sealed sentinel table")
    bank = source.load(folder, digest)
    arms, scores, yes, by_type = endpoints(panel, panel_sha)
    summary = {
        "capture": digest,
        "model": panel_sha,
        "models": list(arms),
        "readers": list(source.METHODS),
        "copies": [0, 0.5, 1],
        "phases": ["clean", "stale", "repaired", "rolledBack"],
        "axes": "Source hits per 32: reader, copy, phase. Answers per 32 prefix model. Delta: linked minus first three readers by copy. Timings: five SQL readers only, p05/p50/p95.",
        **evaluate(bank, scores, yes),
    }
    if not verify:
        return summary
    stem = {7: "paired", 9: "focus", 13: "twostate", 14: "mistake", 17: "boundwrite"}[
        len(arms)
    ]
    saved = json.loads((folder / f"{stem}-scores.json").read_text())
    if saved != summary:
        raise ValueError("Changed scorecard")
    return {
        "reproduced": True,
        "model": panel_sha,
        "capture": digest,
        "sqlite": replay.verify(bank),
        "crossing": math.verify(bank, by_type, saved),
        "bootstrap": audit_bootstrap(bank, saved),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["score", "verify"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    parser.add_argument("model", type=Path)
    parser.add_argument("model_digest")
    a = parser.parse_args()
    result = report(a.folder, a.digest, a.model, a.model_digest, a.action == "verify")
    print(json.dumps(result, allow_nan=False, sort_keys=True))
