"""R835. Equal-width linear readout of pre-check, post-check, and change in hidden state."""

import json

import numpy as np
import rtm_pair_update_audit as audit
import torch

b, fit, second, ROOT = audit.b, audit.fit, audit.second, audit.ROOT


def evaluate(raw, hidden, y, ref):
    x, r = hidden["aligned"], hidden["random"]
    features = {
        "updated": x[..., 1, :],
        "pre": x[..., 0, :],
        "delta": x[..., 1, :] - x[..., 0, :],
        "random": r[..., 1, :],
        "randomDelta": r[..., 1, :] - r[..., 0, :],
        "linear": raw[..., 1, :],
    }
    scores = {k: fit.utility.internal.ridge(v[:4], y, v[4:])[..., 0] for k, v in features.items()}
    results = [second.evaluate(v, {k: a[i] for k, a in scores.items()}) for i, v in enumerate(audit.update.TEST)]
    stats = second.summary(results)["scores"]
    assert abs(stats["linear"]["brier"] - ref["brier"]["linear"]) < 1e-12
    gain = {
        k: s["brier"] - stats["updated"]["brier"] for k, s in stats.items() if k not in ("updated", "first", "both")
    }
    gain["quadraticInternal"] = ref["brier"]["updated"] - stats["updated"]["brier"]
    gain["quadraticDirect"] = ref["brier"]["quadratic"] - stats["updated"]["brier"]
    blocks = np.stack([s["linear"] - s["updated"] for s, _, _ in results]).reshape(4, 4, 8, -1).mean((2, 3))
    bounds = second.audit.bootstrap(blocks)
    assert abs(blocks.mean() - gain["linear"]) < 1e-12
    novel = stats["linear"]["novel"] - stats["updated"]["novel"]
    return {
        "brier": {k: v["brier"] for k, v in stats.items()},
        "gain": gain,
        "bounds": bounds,
        "novel": novel,
        "pass": min(gain.values()) >= 0.0005 and bounds[0] > 0 and novel >= 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = b.fresh.read(ROOT / "rtm-autoresearch-834-inputs.json.gz")["rows"]
    reference = json.loads((ROOT / "rtm-autoresearch-834-update.json").read_bytes())
    assert audit.study.digest(rows) == reference["inputs"]
    raw = np.array([r[1] for r in rows]).reshape(audit.update.SHAPE)
    y = audit.target()
    reports = {}
    for name, ref in reference["models"].items():
        path = ROOT / f"rtm-autoresearch-834-{name}.json.gz"
        assert ref["sha256"] == b.decoder.sha256_file(path) and ref["ordinaryPreserved"]
        states = fit.states(b.fresh.read(path), raw.shape)
        reports[name] = evaluate(raw, states, y, ref)
    b.decoder.print_report(
        {"run": 835, "newTargets": 0, "models": reports, "advance": all(s["pass"] for s in reports.values())}
    )
