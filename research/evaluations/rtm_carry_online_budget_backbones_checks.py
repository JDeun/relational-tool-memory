"""R3254. Validate cross-backbone publication and reproduce the joint inference."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_audit as audit
import rtm_carry_online_budget_backbones as study
import torch

seal = study.seal
ROOT = seal.REPO
RESULT = study.ROOT / "rtm-autoresearch-3254-budget-comparison.json"


def verify_publication(key):
    lock = json.loads(study.LOCK.read_text())
    paths = [study.LOCK]
    for name, digest in lock["files"].items():
        p = (
            Path(__file__).with_name(name)
            if name.endswith(".py")
            else study.ROOT / name
        )
        assert study.sha(p) == digest
        paths.append(p)
    for p in paths:
        rel = p.resolve().relative_to(ROOT)
        git = subprocess.check_output(
            ["git", "rev-parse", f"{key}:{rel}"], cwd=ROOT, text=True
        ).strip()
        blob = p.read_bytes()
        assert hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() == git
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", study.REGISTRATION, key],
        cwd=ROOT,
        check=True,
    )
    return len(paths)


def check(summary):
    main = json.loads(study.RESULT.read_text())
    count = verify_publication(main["publication"])
    assert (
        study.sha(study.RESULT) == summary["primary"]
        and study.sha(study.LOCK) == summary["commitment"]
    )
    entries = seal.panel.b.fresh.read(seal.panel.PATH)["entries"]
    labels = [
        study.primary.decode(
            e, seal.panel.b.fresh.read(seal.target(e["version"])), main["seal"]
        )
        for e in entries
    ]
    y, phase = [np.concatenate(t) for t in zip(*labels, strict=True)]
    masks = study.primary.masks(y, phase, entries)
    with np.load(seal.frozen.PATH) as f:
        x = f["one"]
        p = f["pairs"][:, :, :, 5]
        diff = (x - p) * (x + p - 2 * y[:, None])
    samples = []
    point = []
    stored = []
    for name, z, _ in study.load():
        data = summary["models"][name]
        for i, env in enumerate(("usual", "shifted")):
            draws = np.random.default_rng(study.SEEDS[i]).multinomial(
                32, np.ones(32) / 32, (20000, 4)
            )
            for t, s in enumerate(("alarm", "fourth")):
                tag = f"{env}/{s}"
                groups = [
                    audit.group(z[:, t, j : j + 32], diff[t, j : j + 32])
                    for j in range(128 * i, 128 * (i + 1), 32)
                ]
                g, jack = [np.concatenate(b, axis=1) for b in zip(*groups, strict=True)]
                for phase, m in masks.items():
                    active = m[128 * i : 128 * (i + 1)]
                    for k, val in data["rows"][tag + "/" + phase].items():
                        assert abs(val - g[audit.NAMES.index(k)][active].mean()) < 1e-14
                for k in study.TARGETS:
                    effect = jack[4] - jack[audit.NAMES.index(k)]
                    point.append(effect.mean())
                    stored.append(data["contrasts"][tag + "/" + k])
                    samples.append(
                        np.einsum("bij,ij->b", draws, effect.reshape(4, 32)) / 128
                    )
    assert len(stored) == 80
    boot = np.stack(samples, axis=1)
    std = boot.std(axis=0, ddof=1)
    if (std > 0).all():
        maximum = ((boot - point) / std).max(axis=1)
        c = np.percentile(maximum, 95)
        np.testing.assert_allclose(
            [v["lower"] for v in stored], point - c * std, atol=1e-13, rtol=0
        )
    else:
        assert summary["critical"] is None
    np.testing.assert_allclose([v["mean"] for v in stored], point, atol=1e-14, rtol=0)
    for data in summary["models"].values():
        positive = all(
            v["lower"] is not None and v["lower"] > 0
            for v in data["contrasts"].values()
        )
        safe = sum(
            v["internal"] >= 0
            for k, v in data["rows"].items()
            if not k.endswith("/all")
        )
        assert safe == data["protected"] and data["pass"] == (positive and safe == 20)
    print(count, "published artifacts and 80 paired comparisons checked")


def smoke():
    name, z, _ = next(study.load())
    assert name == "0.8B"
    rng = np.random.default_rng(325403)
    diff = rng.normal(size=(2, 256, 9, 64))
    masks = {
        "all": np.ones((256, 64), bool),
        **{str(i): rng.random((256, 64)) > 0.5 for i in range(5)},
    }
    main = study.primary.score(z, diff, masks)
    delta, rows, _ = study.score(z, diff, masks)
    assert delta.shape == (2, 128, 10)
    for tag, values in rows.items():
        for k, v in values.items():
            assert main["rows"][tag]["mean"][k] == v
    print("cross-backbone and primary estimands agree")


if __name__ == "__main__":
    torch.set_num_threads(1)
    smoke()
    if RESULT.exists():
        check(json.loads(RESULT.read_text()))
