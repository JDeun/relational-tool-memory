"""R768. Preserve the queried target/confirmation table while masking nuisance profiles."""

import argparse
from pathlib import Path

import numpy as np
import rtm_joint_cells as joint
import torch

from rtm_model.revision_evidence import digest

regime, b = joint.regime, joint.b
ROOT = joint.ROOT


def data():
    archive = b.fresh.read(ROOT / "rtm-autoresearch-756-regime-evidence.json.gz")
    assert digest(archive["sealed"]) == archive["seal"]
    sealed = archive["sealed"]
    old = sealed["training"] + sealed["data"]["tests"]
    rows = [case["row"] for case in old]
    assert len(rows) == 768
    matrix = torch.tensor([m for _, m, _ in rows], dtype=torch.float64)
    uniform = joint.cells(matrix).repeat(1, 4) / 4
    assert torch.equal(joint.cells(uniform), joint.cells(matrix))
    for reply in (0, 1):
        obs = torch.full((768,), reply)
        assert torch.equal(joint.condition(joint.cells(matrix), obs), joint.condition(joint.cells(uniform), obs))
    selected = [(c, m, 0.5) for (c, _, _), m in zip(rows, uniform.tolist(), strict=True)]
    return archive, selected


def predict(x, ctx, targets, reply, n):
    output = x.new_full((256,), torch.nan)
    for k in range(4):
        a = ctx[:n] == k
        for y in (0, 1):
            c = (ctx[n : n + 256] == k) & (reply == y)
            center, scale, coef, bias = joint.delayed.probe.fit(x[:n][a], targets[:n, y][a], "linear", 0.01)
            output[c] = (bias + ((x[n : n + 256][c] - center) / scale) @ coef).clamp(0, 1)
    assert torch.isfinite(output).all()
    return output.numpy()


def audit(files):
    fresh, rows = data()
    training = joint.delayed.examples()
    tests = fresh["sealed"]["data"]["tests"]
    ctx, original = joint.inputs(training, fresh)
    targets = torch.tensor([s["targets"] for s in training], dtype=torch.float64)
    forecasts, _ = joint.delayed.forecasts(
        training, [ROOT / f"rtm-autoresearch-751-{n}.json.gz" for n in joint.delayed.probe.MODELS]
    )
    actual = list(joint.delayed.labels(training[256:]))
    for t in tests:
        j, i = t["index"]
        run = regime.RUNS[j // 16]
        regime.trial.select_fixture(run)
        scope = fresh["sealed"]["data"]["groups"][str(run)][j % 16]
        meta = scope["meta"]
        packet = fresh["outcomes"][meta["name"]][i]
        actual.append(regime.trial.verified_outcome(meta, scope["rows"][i], packet, fresh["seal"], scope["split"]))
    models = {}
    for file in files:
        proof = b.fresh.read(file)
        model = proof["model"]
        assert model in regime.MODELS and model not in models
        reference = fresh["sealed"]["proofs"][model]
        assert all(proof[k] == reference[k] for k in ("calibration", "bridge", "geometry", "report", "public"))
        assert proof["input"] == digest(rows)
        suites = proof["ordinary"].values()
        preserved = sum(s["cases"] for s in suites) == 612 and all(s["maxLogitDelta"] == 0 for s in suites)
        aligned = (
            torch.tensor(proof["aligned"], dtype=torch.float64)
            - torch.tensor(proof["anchors"], dtype=torch.float64)[ctx, 16:]
        )
        results = {}
        for run, n, ref in ((751, 256, forecasts), (756, 512, fresh["sealed"]["predictions"])):
            block = (training + tests)[n : n + 256]
            reply = torch.tensor([t["reply"] for t in block])
            novel = np.asarray([t["novel"] for t in block])
            y = np.array(actual[n - 256 : n])
            key = model + "/aligned"
            old = predict(original[key], ctx, targets, reply, n)
            np.testing.assert_allclose(old, np.asarray(ref[key]), rtol=0, atol=1e-10)
            new = predict(aligned, ctx, targets, reply, n)
            direct = np.asarray(ref["direct"])
            loss = [float(np.mean((value - y) ** 2)) for value in (old, new)]
            mse = [float(np.mean((value - direct) ** 2)) for value in (old, new)]
            results[str(run)] = {
                "brier": loss,
                "mse": mse,
                "vsDirect": joint.delayed.compare((direct - y) ** 2 - (new - y) ** 2, novel),
                "pass": loss[1] <= loss[0] + 0.0005 and mse[1] <= 0.9 * mse[0],
            }
        models[model] = {
            "results": results,
            "preserved": preserved,
            "sha256": joint.delayed.probe.hidden.sha256_file(file),
            "advance": preserved and all(z["pass"] for z in results.values()),
        }
    return {
        "run": 768,
        "order": ["full", "selected"],
        "models": models,
        "testCases": 512,
        "conditionalPreserved": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("prepare").add_argument("output", type=Path)
    sub.add_parser("audit").add_argument("files", nargs=2, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        b.fresh.write(args.output, {"rows": data()[1]})
    else:
        b.decoder.print_report(audit(args.files))
