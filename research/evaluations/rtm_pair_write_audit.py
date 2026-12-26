"""Replay the numerical checks of a one-step internal memory update on a second host."""

import json
from pathlib import Path

import numpy as np
import rtm_pair_write as write

ROOT = Path("research/results")


def audit(path, data):
    r = write.fresh.read(path)
    assert r["inputs"] == write.projection.digest(data)
    name = r["model"]
    assert r["bridge"] == write.fresh.BRIDGES[674][name][1]
    grad = np.array(r["gradient"])
    matrix = np.array(r["matrix"])
    assert grad.shape == matrix.shape == (8, 8) and np.isfinite(grad).all()
    assert np.isclose(np.linalg.norm(grad), r["norm"], atol=1e-8, rtol=1e-6) and r["norm"] > 0
    np.testing.assert_allclose(matrix, -0.05 * grad / r["norm"], rtol=1e-6, atol=1e-8)
    z = {k: np.array(v) for k, v in r["logits"].items()}
    assert all(a.shape == (32,) and np.isfinite(a).all() for a in z.values())
    for k, a, c in (
        ("initial", "initial", "frozen"),
        ("withdraw", "prior", "withdrawn"),
        ("restore", "updated", "restored"),
    ):
        assert abs(np.max(np.abs(z[a] - z[c])) - r["errors"][k]) < 1e-7
    for k, a in (("before", "initial"), ("after", "updated")):
        loss = np.mean((1 / (1 + np.exp(-z[a])) - np.array(data["labels"])) ** 2)
        assert abs(loss - r[k]) < 1e-6
    passed = r["frozen"] and max(r["errors"].values()) <= 1e-6 and np.any(z["initial"] != z["updated"])
    assert bool(passed) == r["pass"]
    return {k: v for k, v in r.items() if k not in ("matrix", "gradient", "logits")} | {
        "sha256": write.hidden.sha256_file(path)
    }


if __name__ == "__main__":
    data = write.fresh.read(ROOT / "rtm-autoresearch-839-inputs.json.gz")
    assert data == write.prepare()
    reports = [audit(ROOT / f"rtm-autoresearch-839-{n}.json.gz", data) for n in ("olmo-1b", "qwen-2b")]
    assert [r["model"] for r in reports] == ["olmo-1b", "qwen-2b"]
    print(
        json.dumps(
            {
                "run": 839,
                "trainingTargets": 32,
                "newTargets": 0,
                "reports": reports,
                "reversible": all(r["pass"] for r in reports),
            },
            indent=2,
            sort_keys=True,
        )
    )
