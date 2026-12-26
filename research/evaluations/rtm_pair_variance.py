"""R861. Use future conditional variance in training only, then score on actual outcomes."""

import json

import rtm_pair_balanced as panel
import torch

b, ROOT, policy = panel.b, panel.ROOT, panel.policy


def policy_scores(raw, states, train_values, anchored):
    assert train_values.shape == (4, 32, 8)
    target = train_values
    if anchored:
        target = target - policy.direct_scores(raw[1, :4])["value"]
    scores = panel.score_table(raw, states, target[..., None])
    if anchored:
        for k in ("linear", "quadratic", "internal", "pre", "random", "removed"):
            scores[k] = scores[k] + scores["value"]
    return scores


def evaluate(raw, states, train_values, base, full, novel, ref):
    table = {}
    for name, anchored in (("forecast", False), ("residual", True)):
        scores = policy_scores(raw, states, train_values, anchored)
        stats = panel.evaluate(
            scores, base, full, novel, ref["ordinaryPreserved"], removed="value" if anchored else "uniform"
        )
        for k in ("none", "uniform", "crossing", "value", "uncertainty"):
            assert abs(stats["brier"][k] - ref["brier"][k]) < 1e-12
        stats["vsOutcomeTraining"] = ref["brier"]["internal"] - stats["brier"]["internal"]
        stats["pass"] = stats["pass"] and stats["vsOutcomeTraining"] > 0
        table[name] = stats
    return table


def run():
    ref = json.loads((ROOT / "rtm-autoresearch-860-balanced.json").read_bytes())
    raw, (base, full), novel, values = panel.samples(with_value=True)
    assert ref["inputDigest"] == panel.source.study.digest(panel.rows(raw))
    models = {}
    for name in policy.MODELS:
        path = ROOT / f"rtm-autoresearch-860-{name}.json.gz"
        report = ref["models"][name]
        assert b.decoder.sha256_file(path) == report["sha256"]
        states = panel.fit.states(b.fresh.read(path), raw.shape)
        models[name] = evaluate(raw, states, values[:4], base[4:], full[4:], novel[4:], report)
    # This diagnostic can see the rest of the held stream. No feature or policy consumes it.
    current = policy.direct_scores(raw[1, 4:])["value"]
    actual = base[4:] - full[4:]
    diagnostics = {}
    for k, z in (("current", current), ("futureVariance", values[4:]), ("realized", actual)):
        p = panel.allocation(z)
        diagnostics[k] = float((base[4:] - p * actual).mean())
    return {
        "run": 861,
        "newTargets": 0,
        "heldTargets": 896,
        "checks": 32,
        "models": models,
        "hindsight": diagnostics,
        "advance": {k: all(r[k]["pass"] for r in models.values()) for k in ("forecast", "residual")},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(run())
