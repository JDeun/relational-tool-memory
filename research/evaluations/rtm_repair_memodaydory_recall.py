"""Fit a replaceable layer-42 relation memory on three retired synthetic panels."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_mistake_prepare import design, targets
from rtm_repair_memodaydory_recall_fit import audit, features, fit, verify

REG = "0aded71f428df3e824a4eb22076c18b84fa14302"
SOURCES = (
    (
        "toggle-10bdce16e",
        980001,
        "0bf661e7c30c1bdc4eb1488bc5142660fb5bd6720e41c08587b36bc1537d1101",
    ),
    (
        "repeat-613f25677",
        980101,
        "4a80ffdc0ac05f3068a0e6964feaf364094d839d59e2e070fe5f039897d35c98",
    ),
    (
        "divide-491e9636b",
        980301,
        "7c3cdc58079842139b34aeb3a1f7493919e60a7c8207364410ae1f9b325e241f",
    ),
)
META = {
    "registration": REG,
    "source": [list(t) for t in SOURCES],
    "arm": 8,
    "checkpoint": "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
    "layer": 42,
    "ridge": 1,
    "threshold": 0.25,
    "referenceColumns": ["panel", "batch", "pair", "situation", "question", "language"],
}


def archive():
    states, labels, refs, flags = [], [], [], []
    for i, (name, seed, seal) in enumerate(SOURCES):
        root = io.ROOT / ("rtm-dory2-cpu-" + name)
        source = root / (name.split("-")[0] + ".json")
        checked = json.loads((root / "check.json").read_text())
        if checked.get("seal") != seal or checked.get("reproduced") is not True:
            raise ValueError("Unverified previous experiment")
        raw = io.load(source, seal)
        desc = json.loads(source.read_text())
        if (
            desc["checkpoint"] != META["checkpoint"]
            or desc["layer"] != 42
            or desc["loops"] != 1
            or desc["trace"][1] != 8
            or desc["arms"][8] != "never"
            or raw["early"][1].any()
            or desc["questions"] != io.sha(root / "questions.npz")
        ):
            raise ValueError("Invalid unedited training endpoint")
        layout = design(seed)[1].ravel()
        yes, conflict, english = targets(seed)
        if (
            not np.array_equal(conflict, yes[..., 0] ^ yes[..., 1])
            or not np.array_equal(raw["numeric"].ravel(), layout // 2 % 2 == 0)
            or not np.array_equal(english.ravel(), layout % 2 == 0)
        ):
            raise ValueError("Inconsistent panel provenance")
        x = raw["h42"][1]
        if x.dtype != np.float32 or x.shape != (8, 8, 3072):
            raise ValueError("Incorrect pre-write states")
        states.append(x.reshape(32, 2, 3072))
        labels.append(np.where(conflict.ravel(), 1, -1).astype(np.int8))
        j = np.arange(32)
        refs.append(
            np.stack(
                [
                    j * 0 + i,
                    j // 4,
                    j % 4,
                    i * 8 + layout // 4,
                    layout // 2 % 2,
                    layout % 2,
                ],
                1,
            )
        )
        flags.append(np.stack([~raw["shared"].ravel(), raw["signal"].ravel()], 1))
    return tuple(map(np.concatenate, (states, labels, refs, flags)))


def replay(x, y, groups):
    """Recreate every relation weight from the retained observation IDs."""
    w = fit(x, y)
    verify(x, y, w)
    phi = features(x)
    if phi.tobytes() != features(x[:, ::-1]).tobytes():
        raise ArithmeticError("Pair order changed features")
    full = phi @ w.astype(float)
    held = audit(x, y, groups)
    removed, changed = [], []
    live = y.copy()
    for i in np.unique(groups):
        mask = groups == i
        without = fit(x[~mask], live[~mask])
        predict = phi @ without.astype(float)
        np.testing.assert_allclose(predict[mask], held[mask], rtol=1e-11, atol=1e-11)
        removed.append(predict)
        live[mask] *= -1
        modified = fit(x, live)
        changed.append(phi @ modified.astype(float))
        live[mask] = y[mask]
        rebuilt = fit(x, live)
        if (
            rebuilt.tobytes() != w.tobytes()
            or (phi @ rebuilt.astype(float)).tobytes() != full.tobytes()
        ):
            raise ArithmeticError("Restoration did not reproduce original bits")
    return {
        "weight": w,
        "held": held,
        "full": full,
        "removed": np.stack(removed),
        "changed": np.stack(changed),
    }


def capture(folder):
    x, y, ref, _ = archive()
    raw = replay(x, y, ref[:, 3])
    with (folder / "weight.npz").open("xb") as handle:
        np.savez(handle, weight=raw["weight"])
    io.save(
        folder / "recall.json",
        {**META, "weightHash": io.sha(folder / "weight.npz")},
        {**raw, "ref": ref},
    )


def score(values, y):
    keep = abs(values) >= 0.25
    correct = (values > 0) == (y == 1)
    return {
        "n": len(y),
        "right": int((correct & keep).sum()),
        "wrong": int((~correct & keep).sum()),
        "abstain": int((~keep).sum()),
        "forced": int(correct.sum()),
    }


def summarize(folder, seal):
    path = folder / "recall.json"
    raw = io.load(path, seal)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in META.items()) or meta.get(
        "weightHash"
    ) != io.sha(folder / "weight.npz"):
        raise ValueError("Changed memory or protocol")
    x, y, ref, flags = archive()
    groups = ref[:, 3]
    restored = replay(x, y, groups)
    with np.load(folder / "weight.npz", allow_pickle=False) as frozen:
        np.testing.assert_array_equal(frozen["weight"], raw["weight"])
    if set(raw) != {*restored, "ref"} or not np.array_equal(ref, raw["ref"]):
        raise ValueError("Changed index")
    verify(x, y, raw["weight"])
    for key, value in restored.items():
        observed = raw[key]
        if (
            observed.shape != value.shape
            or observed.dtype != value.dtype
            or not np.isfinite(observed).all()
        ):
            raise ValueError("Invalid captured scores")
        np.testing.assert_allclose(observed, value, rtol=1e-6, atol=1e-7)
    h = raw["held"]
    masks = {
        "all": groups >= 0,
        "numeric": ref[:, 4] == 0,
        "category": ref[:, 4] == 1,
        "agree": y == -1,
        "conflict": y == 1,
    }
    masks.update({s[0]: ref[:, 0] == j for j, s in enumerate(SOURCES)})
    by = {}
    for key, m in masks.items():
        by[key] = {
            **score(h[m], y[m]),
            "equalRule": int((flags[m, 0] == (y[m] == 1)).sum()),
            "signalRule": int((flags[m, 1] == (y[m] == 1)).sum()),
        }

    def transitions(v):
        def decisions(z):
            return np.where(abs(z) >= 0.25, np.sign(z), 0)

        active = decisions(v) != decisions(raw["full"])
        other = groups[None, :] != np.arange(24)[:, None]
        return {
            "changedGroups": int(active.any(1).sum()),
            "changedRows": int(active.sum()),
            "otherRows": int((active & other).sum()),
        }

    return {
        "seal": seal,
        "verified": True,
        "restored": 24,
        "weightBytes": raw["weight"].nbytes,
        "heldOut": by,
        "withdrawal": transitions(raw["removed"]),
        "reversal": transitions(raw["changed"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("capture", "score"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("seal", nargs="?")
    args = parser.parse_args()
    if args.stage == "capture" and args.seal is None:
        capture(args.folder)
    elif args.stage == "score" and args.seal:
        print(
            json.dumps(
                summarize(args.folder, args.seal), sort_keys=True, allow_nan=False
            )
        )
    else:
        parser.error("Seal needed for scoring only")
