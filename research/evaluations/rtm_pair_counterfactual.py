"""R844. Keep the target, the other record and the inspected position paired."""

import json

import numpy as np
import rtm_pair_update as update

ROOT, b, audit = update.ROOT, update.b, update.second.audit


def branches(x):
    # Decode the pre-check table only. Bit 0 selects A, bit 1 selects B.
    _, _, weights = update.study.fit.utility.internal.decode(x)
    support = np.stack([weights[..., [1, 3]].sum(-1), weights[..., [2, 3]].sum(-1)], -1)
    prior, off, on, _ = update.study.veto.candidates(x)
    np.testing.assert_allclose(prior[..., None].repeat(2, -1), off + support * (on - off), atol=1e-12, rtol=0)
    return prior[..., None].repeat(2, -1), off, on, support


def align(prior, off, on, support, checked):
    # Pair over inspected position and fixed provenance of the other record.
    paired = []
    for valid in (0, 1):
        history = np.array([[3, 2], [1, 0]])[valid]
        other = np.array([[3, 1], [2, 0]])[valid]

        def pick(a, history=history, other=other):
            return np.stack([a[..., 0][:, history], a[..., 1][:, other]], axis=1)

        np.testing.assert_array_equal(pick(checked), pick(on if valid else off))
        paired.append(np.stack([pick(z) for z in (prior, off, on, support)]))
    return paired


def load():
    path = ROOT / "rtm-autoresearch-837-streams.json.gz"
    assert b.decoder.sha256_file(path) == json.loads((ROOT / "rtm-autoresearch-837-delay.json").read_bytes())["sha256"]
    archive = b.fresh.read(path)
    rows = []
    for v in update.TEST:
        d = archive[str(v)]
        arc = update.read(v)
        assert d["seal"] == arc["seal"]
        np.testing.assert_array_equal(d["flags"], arc["sealed"]["flags"])
        assert d["novel"] == arc["sealed"]["data"]["novel"]
        with audit.rep.activate(v):
            y = update.study.run.outcomes(arc)[:, :8]
        np.testing.assert_array_equal(y, d["y"])
        prior, off, on, support = branches(np.asarray(d["x"]))
        flags = np.asarray(d["flags"], bool)
        np.testing.assert_array_equal(flags, np.tile([[1, 1], [1, 0], [0, 1], [0, 0]], (32, 1, 1)))
        checked = np.where(flags[:, :, None, :], on, off)
        p = arc["sealed"]["predictions"]
        np.testing.assert_allclose(checked, p["checked"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(prior[..., 0], p["none"], atol=1e-10, rtol=0)
        paired = align(prior, off, on, support, checked)
        rows.append((np.stack(paired), y, np.asarray(d["novel"], bool)))
    pairs, y, novel = map(np.stack, zip(*rows, strict=True))
    assert pairs.shape == (4, 2, 4, 32, 2, 2, 8) and y.shape == (4, 32, 8)
    return pairs, y, novel


def assess(values, y, novel, valid):
    prior, off, on, support = values.transpose(1, 0, 2, 3, 4, 5)
    target = y[:, :, None, None, :]
    losses = {k: (z - target) ** 2 for k, z in {"prior": prior, "drop": off, "use": on}.items()}
    gains = {k: losses[k] - losses["use" if valid else "drop"] for k in ("prior", "drop" if valid else "use")}
    details = {}
    passed = True
    for name, d in gains.items():
        blocks = d.reshape(4, 4, 8, -1).mean((2, 3))
        bounds = audit.bootstrap(blocks)
        by_support = {}
        for key, mask in (("weak", support <= 0.5), ("strong", support > 0.5)):
            by_support[key] = {"paths": int(mask.sum()), "gain": float(d[mask].mean()) if mask.any() else None}
        details[name] = {
            "gain": float(d.mean()),
            "bounds": bounds,
            "byFamily": blocks.mean(1).tolist(),
            "first": float(d[..., 0].mean()),
            "later": float(d[..., 1:].mean()),
            "novel": float(d[novel].mean()),
            "support": by_support,
        }
        passed &= bounds[0] > 0 and (name == "prior" or d.mean() >= 0.001)
    return {"brier": {k: float(v.mean()) for k, v in losses.items()}, "benefit": details, "pass": bool(passed)}


if __name__ == "__main__":
    pairs, y, novel = load()
    results = {k: assess(pairs[:, i], y, novel, i) for i, k in enumerate(("mismatched", "matched"))}
    expected = (results["mismatched"]["brier"]["drop"] + results["matched"]["brier"]["use"]) / 2
    assert abs(expected - 0.192099) < 1e-6
    b.decoder.print_report(
        {
            "run": 844,
            "newTargets": 0,
            "heldTargets": y.size,
            "results": results,
            "pass": all(v["pass"] for v in results.values()),
        }
    )
