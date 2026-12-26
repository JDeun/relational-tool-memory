"""R868. Audit posterior-only updates against fixed and fitted direct competitors."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_confirm_score as score
import rtm_pair_symmetric as model
import torch

signed = score.protocol
b, ROOT, train = signed.b, signed.ROOT, model.train


def prepare(s):
    rows = b.fresh.read(ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"]
    assert signed.digest(rows) == b.fresh.read(ROOT / "rtm-autoresearch-840-olmo-1b.json.gz")["inputs"]
    assert s["batch"]["frozen"] == score.trial.frozen()
    all_rows = rows + s["batch"]["sets"]
    sets = [{"version": r["version"], "x": r["x"]} | ({"y": r["y"]} if i < 4 else {}) for i, r in enumerate(all_rows)]
    bridges = {name: {k: r[k] for k in ("bridge", "layer", "public")} for name, r in s["batch"]["frozen"].items()}
    return {"sets": sets, "bridges": bridges}, all_rows


def interventions(rows):
    mismatched = ~np.asarray([np.array(r["x"])[..., [10, 11, 14, 15]].sum(-1) > 0.25 for r in rows])
    original = np.asarray([r["x"] for r in rows])[mismatched]
    assert original.shape == (1024, 16)
    digests = {}
    for v, tag in ((865, "invalidated"), (867, "donor")):
        raw = b.fresh.read(ROOT / f"rtm-autoresearch-{v}-inputs.json.gz")
        digests[str(v)] = signed.digest(raw)
        assert digests[str(v)] == json.loads((ROOT / f"rtm-autoresearch-{v}-{tag}.json").read_bytes())["inputDigest"]
        np.testing.assert_array_equal(original, raw["original"])
        np.testing.assert_array_equal(
            model.symmetric(original).astype("f"), model.symmetric(np.asarray(raw["changed"])).astype("f")
        )
    return digests


def labels(rows, s, key):
    ys = [r["y"] for r in rows[:4]]
    for v in score.trial.COHORTS:
        result = b.fresh.read(signed.outcome_path(v))
        assert result["seal"] == key and result["run"] == v
        with score.trial.active(v):
            ys.append(signed.study.run.outcomes(result | {"sealed": s["entries"][str(v)]})[:, :8])
    return np.array(ys).reshape(2, 32 * 32)


def controls(data, *, symmetric=True):
    active = model.encode(data) if symmetric else data
    m, d = train.tensors(active[:4], "cpu")
    y = train.labels(data[:4], "cpu")
    held, change = train.tensors(active[4:], "cpu")
    report = {}
    for name, fn in (("linear", train.direct), ("bilinear", signed.control.direct)):
        matrix, _ = train.train(fn, m, d, y)
        report[name] = fn(held, change, matrix).numpy()
    return report


def report(paths, source, all_rows, s, key):
    assert source == b.fresh.read(ROOT / "rtm-autoresearch-868-inputs.json.gz")
    digests = interventions(all_rows[4:])
    return evaluate(paths, source, all_rows, s, key, 868) | {"invariantInputs": digests}


def evaluate(paths, source, all_rows, s, key, version):
    assert version in (868, 877, 885)
    y = labels(all_rows[4:], s, key)
    novel = np.asarray([r["novel"] for r in all_rows[4:]], bool).reshape(2, 4, 32)
    raw = np.asarray([r["x"] for r in source["sets"][4:]]).reshape(-1, 16)
    direct = controls(source["sets"], symmetric=version == 868)
    result = {}
    for path in paths:
        proof = b.fresh.read(path)
        name = proof["model"]
        assert name not in result and proof["run"] == version and proof["inputs"] == signed.digest(source)
        assert len(proof["trainingLoss"]) == 64 and np.isfinite(proof["trainingLoss"]).all()
        assert np.asarray(proof["matrix"]).shape == (8, 8) and np.isfinite(proof["matrix"]).all()
        p = {k: np.asarray(v) for k, v in proof["predictions"].items()}
        assert all(v.shape == (2048,) and v.min() >= 0 and v.max() <= 1 for v in p.values())
        for key2, offset in (("prior", 0), ("base", 8)):
            np.testing.assert_allclose(p[key2], 2 * raw[:, offset + 1 : offset + 8 : 2].sum(-1), atol=2e-7, rtol=0)
        np.testing.assert_allclose(
            p["anchored"], (p["base"] + (p["internal"] - p["frozen"])).clip(0, 1), rtol=0, atol=2e-7
        )
        panels = {}
        for i, tag in enumerate(("827", "848")):
            sl = slice(i * 1024, (i + 1) * 1024)
            part = proof | {"predictions": {k: v[sl] for k, v in p.items()}}
            trial = {"models": {name: part}, "direct": {k: v[sl] for k, v in direct.items()}}
            item = score.model_score(trial, name, y[i].reshape(4, 32, 8), novel[i])
            if version in (877, 885):
                paired = (p["base"][sl] - y[i]) ** 2 - (p["anchored"][sl] - y[i]) ** 2
                blocks = paired.reshape(4, 4, -1).mean(-1)
                item["blocks"] = blocks.tolist()
                item["bounds"] = signed.pair.audit.bootstrap(blocks)
                item["pass"] = (
                    min(item["gain"][k] for k in ("base", "linear", "bilinear", "removed")) >= 0.001
                    and item["bounds"][0] > 0
                    and item["novelVsBase"] >= 0
                    and item["ordinary"]
                    and max(item["maxDiff"].values()) <= 1e-6
                )
            del item["readSeconds"], item["peakBytes"]
            panels[tag] = item
        result[name] = {
            "sha256": b.decoder.sha256_file(path),
            "panels": panels,
            "trainSeconds": proof["trainSeconds"],
            "readSeconds": proof["readSeconds"],
            "peakBytes": proof["peakBytes"],
        }
    assert tuple(sorted(result)) == (("gemma-e2b",) if version == 885 else score.trial.MODELS)
    return {
        "run": version,
        "inputDigest": signed.digest(source),
        "newTargets": 0,
        "heldTargets": 2048,
        "models": result,
        "pass": all(p["pass"] for r in result.values() for p in r["panels"].values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--proofs", nargs=2, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    s, key = signed.published()
    source, all_rows = prepare(s)
    if args.output:
        model.encode(source["sets"])
        b.fresh.write(args.output, source)
        print(signed.digest(source))
    else:
        paths = args.proofs or [ROOT / f"rtm-autoresearch-868-{name}.json.gz" for name in score.trial.MODELS]
        b.decoder.print_report(report(paths, source, all_rows, s, key))
