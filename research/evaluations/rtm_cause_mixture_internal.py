"""R912. Verify paired internal reads against all frozen R911 controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_cause_mixture_score as direct
import rtm_cause_mixture_train as train
import torch

full, b = direct.full, direct.b


def validate(proof, model, expected_report, run=912):
    assert run in (912, 983, 993, 1105, 1114, 1600) and proof["run"] == run
    if run == 1600:
        import rtm_carry_utility_fit as utility

        assert proof["blocks"] == utility.BLOCKS and proof["objective"] == "weighted"
        assert not {"orientation", "trained", "intervals"}.intersection(proof)
    if run == 1105:
        import rtm_carry_fit as recurrent

        assert proof["intervals"] == recurrent.DIGEST
    assert train.DIGEST == direct.DIGEST
    assert proof["inputs"] == {
        912: train.DIGEST,
        1114: train.TIMED,
        1600: train.TIMED,
    }.get(run, train.ALIGNED)
    assert proof["model"] == model and proof["report"] == expected_report
    assert proof["times"] == list(train.TIMES) and proof["checkRows"] == 3072
    assert set(proof["checks"]) == {
        "first",
        "remove",
        "currentOnly",
        "withdraw",
        "restore",
        "rotate",
    }
    assert all(0 <= s < np.inf for s in proof["checks"].values())
    matrix = np.array(proof["matrix"])
    assert matrix.shape == (8, 8) and np.isfinite(matrix).all()
    assert len(proof["loss"]) == 64 and np.isfinite(proof["loss"]).all()
    before, after = (np.asarray(proof["predictions"][k]) for k in ("frozen", "learned"))
    assert before.shape == after.shape == (24576, 3)
    assert np.isfinite(before).all() and np.isfinite(after).all()
    scores = (after - before).reshape(3, 128, 64, 3)
    assert abs(scores[:, :, 0]).max() == proof["checks"]["first"]
    stats = list(proof["ordinary"].values())
    preserved = sum(s["cases"] for s in stats) == 612 and all(
        s["maxLogitDelta"] == 0 for s in stats
    )
    valid = (
        preserved
        and max(proof["checks"].values()) <= 1e-6
        and proof["checks"]["first"] == 0
        and np.linalg.norm(matrix) > 0
    )
    return scores, bool(valid), preserved


def report(folder):
    data, joint, t, y, phase, novel = direct.load()
    preds, history = direct.controls(data, joint)
    old = json.loads((full.ROOT / "rtm-autoresearch-911-mixture.json").read_bytes())
    assert history == old["training"] and old["inputs"] == train.DIGEST
    extra = {k: ((v - y) ** 2).mean((1, 2)) for k, v in preds.items()}
    base = joint[..., 1].sum(-1)
    extra["removed"] = ((base - y) ** 2).mean((1, 2))
    np.testing.assert_allclose(
        direct.forecast(joint, np.zeros(joint.shape[:-1])), base, atol=1e-12, rtol=0
    )
    models = {}
    for model in full.score.MODELS:
        source = full.ROOT / f"rtm-autoresearch-903-{model}.json.gz"
        path = folder / f"r912-{model}.json.gz"
        proof = b.fresh.read(path)
        scores, valid, preserved = validate(
            proof, model, b.fresh.read(source)["report"]
        )
        result = direct.compare(
            direct.forecast(joint, scores), base, y, t, phase, novel, extra
        )
        result["pass"] = result["pass"] and valid
        models[model] = result | {
            "valid": valid,
            "ordinary": preserved,
            "sha256": b.decoder.sha256_file(path),
            **{
                k: proof[k]
                for k in ("trainSeconds", "readSeconds", "peakBytes", "checks")
            },
        }
    return {
        "run": 912,
        "inputs": train.DIGEST,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": models,
        "pass": all(s["pass"] for s in models.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    b.decoder.print_report(report(parser.parse_args().folder))
