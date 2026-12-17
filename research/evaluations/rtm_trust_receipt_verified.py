"""R1502. Verify the R1468 archive and both continuations without making new requests."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_receipt_trial as trial
import torch

REF = trial.root / "rtm-autoresearch-1468-trial.json"
LOCK = "7c26d5dd1afac4c1b4d7d0a76cfbee6616a18c9b55d4094002b0f1b7be1f29dc"


def restore(branches, flags, actions):
    n = len(actions)
    bit = flags[np.arange(n), actions[:, 1]]
    return np.where(bit[:, None], branches[..., 1], branches[..., 0])


def verified():
    ref = json.loads(REF.read_bytes())
    obs, states, pred, acts, flags, _, key = trial.load()
    assert ref["commitment"] == key == LOCK and len(acts) == 34
    labels = []
    for item, row in zip(obs, states, strict=True):
        v = item["version"]
        path = trial.target(v)
        assert trial.sha(path) == ref["targets"][str(v)]
        arc = trial.b.fresh.read(path)
        assert arc["publication"] == ref["publication"]
        labels.append(trial.decode(item, row, arc, key)[0])
    y = np.concatenate(labels)
    c = trial.b.fresh.read(trial.main.PATH)
    base, conditional = map(np.asarray, (c["direct"], c["conditional"]))
    np.testing.assert_array_equal(base, pred["none"])
    raw = trial.data.flatten(states)
    np.testing.assert_allclose(conditional, raw["conditional"], atol=1e-9, rtol=0)
    for k, a in acts.items():
        branches = trial.plan.paths(base, conditional, a)
        np.testing.assert_array_equal(restore(branches, flags, a), pred[k])
        changed = flags.copy()
        i = np.arange(len(a))
        changed[i, a[:, 1]] = ~changed[i, a[:, 1]]
        wrong = restore(branches, changed, a)
        before = np.arange(64)[None, :] < a[:, 0, None]
        np.testing.assert_array_equal(wrong[before], base[before])
        changed[i, a[:, 1]] = ~changed[i, a[:, 1]]
        np.testing.assert_array_equal(restore(branches, changed, a), pred[k])
    for label, i in (("usual", 0), ("shifted", 128)):
        sl = slice(i, i + 128)
        for k, p in pred.items():
            prior = ref["panels"][label]["horizon"]["brier"][k]
            assert abs(float(np.mean((p[sl] - y[sl]) ** 2)) - prior) < 1e-12
    return {
        "labels": y,
        "flags": flags,
        "base": base,
        "conditional": conditional,
        "mass": raw["mass"],
        "names": np.array(sorted(acts)),
        "actions": np.stack([acts[k] for k in sorted(acts)]),
    }


def fingerprint(arrays):
    from hashlib import sha256

    return trial.digest(
        {
            k: [str(v.dtype), list(v.shape), sha256(v.tobytes()).hexdigest()]
            for k, v in arrays.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    doc = verified()
    with args.output.open("xb") as f:
        np.savez_compressed(f, **doc)
    with np.load(args.output, allow_pickle=False) as z:
        assert fingerprint(z) == fingerprint(doc)
    print(fingerprint(doc))
