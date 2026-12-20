"""Independent pre-score verification using the original R5787 decision procedure."""

import json
from pathlib import Path

import numpy as np
import rtm_regex_backbone as run
import rtm_regex_backbone_inputs as inputs
from rtm_regex_backbone_verify import verify

REVISIONS = {
    "qwen": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "gemma": "433813a669639fd7eaa83155828e9000ed357d53",
}


def replay_decisions(v, results):
    p = results["probabilities"].transpose(0, 2, 1, 3)
    all_p = np.concatenate([p, v["controls"]], axis=1)
    actions = results["decisions"]
    if actions.dtype != np.uint8 or actions.shape != (3, 11, 2, 4, 3, 2048, 5):
        raise ValueError("Invalid archived policy dimensions")
    for i, version in enumerate(np.split(all_p[:, :, 8192:], 3, axis=2)):
        ref = inputs.previous.shared.choose(version, v["c2"], v["c3"])
        for part, key in (
            (0, "verify"),
            (slice(1, 3), "first"),
            (slice(3, 5), "later"),
        ):
            np.testing.assert_array_equal(
                actions[:, :, :, :, i, :, part], ref[key][:, :, :, 2]
            )
    np.testing.assert_array_equal(actions[:, :, :, :, 0], actions[:, :, :, :, 2])
    main = actions[:, 0, 0, 2]
    changed = (main[:, 0] != main[:, 1]).any(-1)
    return {
        "decisions": int(actions.size // 5),
        "verificationCounts": main[:, 0, :, 0].sum(-1).tolist(),
        "changedPolicies": changed.sum(-1).tolist(),
    }


def load(path, expected_hash):
    if run.net.digest(path) != expected_hash:
        raise ValueError("Unexpected output manifest")
    doc = json.loads(path.read_text())
    name = doc["name"]
    live = doc["live"]
    if (
        live["revision"] != REVISIONS[name]
        or live["ordinary"] != [6, 0]
        or live["hiddenBlockRows"] != 129024
    ):
        raise ValueError("Backbone or budget mismatch")
    raw = path.with_suffix(".npz")
    if run.net.digest(raw) != doc["raw"]:
        raise ValueError("Prediction archive changed")
    with np.load(raw, allow_pickle=False) as saved:
        out = {k: saved[k] for k in saved.files}
    for k, value in {
        "run": run.RUN[name],
        "registration": run.REG,
        "inputs": run.INPUT,
        "name": name,
        "arms": run.ARMS,
        "rules": run.RULES,
        "weights": run.WEIGHTS,
        "horizon": run.HORIZON,
        "fee": run.FEE,
    }.items():
        for source in (doc, out):
            np.testing.assert_array_equal(source[k], value)
    if (
        out["lossTrace"].shape != (3, 3, 6, 13)
        or not (np.diff(out["lossTrace"], axis=-1) <= 0).all()
    ):
        raise ArithmeticError("Nonmonotone training")
    v = run.read(inputs.DEST.with_suffix(".npz"))
    checked = verify(v, out)
    policy = replay_decisions(v, out)
    return out, {
        **policy,
        "maxError": checked["maximum"],
        "restored": checked["restoredMax"],
        "gradient": checked["gradientMax"],
        "changed": checked["changedProbabilities"],
        "timing": live["timing"]["hidden"],
        "name": name,
        "size": raw.stat().st_size,
    }


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(load(Path(sys.argv[1]), sys.argv[2])[1], allow_nan=False))
