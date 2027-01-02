"""Cross-panel orientation and relationship checks for one-row suffix reuse."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_suffix as base
from rtm_repair_memodaydory_recall import archive
from rtm_repair_memodaydory_recall_fit import features
from rtm_repair_memodaydory_witness_check import verify

META = {
    "registration": "4a0b9b96e6c00b79ed33df49eb71657bcc268abe",
    "panels": base.META["panels"],
    "ridge": 1,
    "threshold": 0.25,
    "fold": "panel",
    "arms": [2, 8],
    "strategies": ["stronger", "probeAgreement", "witnessAgreement"],
    "primary": 2,
}


def design(x):
    if (
        x.dtype != np.float32
        or x.ndim != 3
        or x.shape[1] != 2
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected paired finite FP32 states")
    pair = features(x)
    h = x.astype(np.float64)
    h = h / np.maximum(1e-12, np.linalg.norm(h, axis=-1, keepdims=True))
    return pair, np.concatenate((h, np.ones((*h.shape[:2], 1))), axis=2)


def solve(rows, y):
    x = rows.reshape(-1, rows.shape[-1])
    b = y.ravel()
    if x.dtype != np.float64 or len(x) != b.size or not np.isin(b, (-1, 1)).all():
        raise ValueError("Invalid orientation targets")
    w = x.T @ np.linalg.solve(x @ x.T + np.eye(len(x)), b)
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite coefficients")
    return w.astype(np.float32)


def labels(yes):
    if yes.ndim != 2 or yes.shape[1] != 2 or yes.dtype != bool:
        raise ValueError("Expected two booleans per pair")
    return np.where(yes[:, 0] ^ yes[:, 1], 1.0, -1.0), np.where(yes, 1.0, -1.0)


def predict(train, yes, test, groups):
    """Only training targets are passed here. Reverse one endpoint in one situation."""
    if groups.shape != (len(yes),) or not len(groups):
        raise ValueError("Missing training groups")
    corrected = yes.copy()
    corrected[groups == groups.min(), 0] ^= True
    answers = labels(yes)
    modified = labels(corrected)
    corrected[groups == groups.min(), 0] ^= True
    fixed = labels(corrected)
    original = []
    altered = []
    weights = []
    for x, q, y, b, r in zip(train, test, answers, modified, fixed, strict=True):
        w = solve(x, y)
        changed = solve(x, b)
        restored = solve(x, r)
        score = q @ w.astype(np.float64)
        if (
            w.tobytes() != restored.tobytes()
            or score.tobytes() != (q @ restored.astype(np.float64)).tobytes()
        ):
            raise ArithmeticError("Source restoration failed")
        original.append(score)
        altered.append(q @ changed.astype(np.float64))
        weights.append(w)
    return original, altered, weights


def route(z, o, p):
    strong = base.choose(z, p)[0]
    if o.shape != p.shape or o.dtype != np.float64 or not np.isfinite(o).all():
        raise ValueError("Invalid endpoint scores")
    conflict = z > 0
    agrees = ((p[:, 0] > 0) ^ (p[:, 1] > 0)) == conflict
    both = (np.abs(o) >= 0.25).all(axis=1)
    parity = ((o[:, 0] > 0) ^ (o[:, 1] > 0)) == conflict
    matches = np.take_along_axis(
        (o > 0) == (p > 0), strong.clip(min=0)[:, None], axis=1
    ).ravel()
    return np.stack(
        [
            strong,
            np.where(agrees, strong, -1),
            np.where(both & parity & matches, strong, -1),
        ]
    ).astype(np.int8)


def policies(z, o, p, full, widths):
    selection = route(z, o, p)
    pred = []
    budgets = []
    for s in selection:
        routes = np.tile(s, (4, 1))
        pred.append(base.decode(z, routes, full)[:, 0])
        budgets.append(base.cost(routes, widths))
    return {
        "chosen": selection,
        "pred": np.stack(pred, axis=1),
        "budget": np.stack(budgets),
    }


def data():
    x, rel, ref, _ = archive()
    _, other, probe, full, widths = base.inputs()
    yes = np.concatenate(
        [base.targets(seed)[0].reshape(32, 2) for _, seed, _ in base.SOURCES]
    )
    if not np.array_equal(other, ref) or not np.array_equal(labels(yes)[0], rel):
        raise ValueError("Unaligned source panels")
    return design(x), yes, ref, probe, full, widths


def capture():
    rows, yes, ref, probe, full, widths = data()
    result = {"ref": ref}
    z = np.empty(96)
    o = np.empty((96, 2))
    modified_z = np.empty_like(z)
    modified_o = np.empty_like(o)
    for j in range(3):
        held = ref[:, 0] == j
        if held.sum() != 32 or np.intersect1d(ref[held, 3], ref[~held, 3]).size:
            raise ValueError("Overlapping panels")
        predictions, changed, weights = predict(
            tuple(a[~held] for a in rows),
            yes[~held],
            tuple(a[held] for a in rows),
            ref[~held, 3],
        )
        z[held], o[held] = predictions
        modified_z[held], modified_o[held] = changed
        result[f"relation{j}"], result[f"orientation{j}"] = weights
    result.update(
        z=z, orientation=o, modifiedZ=modified_z, modifiedOrientation=modified_o
    )
    result.update(policies(z, o, probe, full, widths))
    return result


def audit_fit(x, y, q, saved, score):
    """Solve the rectangular training problem by SVD; no dual Gram matrix."""
    mat = x.reshape(-1, x.shape[-1])
    u, d, vt = np.linalg.svd(mat, full_matrices=False)
    w = vt.T @ ((d / (1 + d * d)) * (u.T @ y.ravel()))
    if saved.dtype != np.float32 or not np.array_equal(saved, w.astype(np.float32)):
        raise ArithmeticError("Independent fitted weights differ after rounding")
    if not np.array_equal(q @ saved.astype(float), score):
        raise ArithmeticError("Incorrect held-out scores")


def count(yes, full, outcome, chosen, z, mask):
    ok = np.concatenate(((full > 0)[:, None], outcome), axis=1)[:, :, mask] == yes[mask]
    active = chosen[:, mask] >= 0
    actual = (yes[mask, 0] ^ yes[mask, 1]) == (z[mask] > 0)
    correct = np.take_along_axis(
        ok[:, 1:], chosen[:, mask].clip(min=0)[None, :, :, None], -1
    )[..., 0]
    return {
        "pairs": int(mask.sum()),
        "hits": ok.sum((2, 3)).tolist(),
        "both": ok.all(-1).sum(-1).tolist(),
        "skipped": active.sum(1).tolist(),
        "incorrectRelation": (active & ~actual).sum(1).tolist(),
        "incorrectAnchorWhenRelationRight": ((~correct) & active & actual)
        .sum(-1)
        .tolist(),
        "fixed": (ok & ~ok[:, :1]).sum((2, 3)).tolist(),
        "lost": (~ok & ok[:, :1]).sum((2, 3)).tolist(),
    }


def score(folder, digest):
    path = folder / "witness.json"
    raw = io.load(path, digest)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in META.items()):
        raise ValueError("Invalid experiment")
    rows, yes, ref, probe, full, widths = data()
    z, o, pred, selected = map(raw.__getitem__, ("z", "orientation", "pred", "chosen"))
    if not np.array_equal(raw["ref"], ref) or not verify(
        z, o, probe, full, selected, pred, yes
    ):
        raise ValueError("Unverified rows")
    for j in range(3):
        held = ref[:, 0] == j
        training = yes[~held].copy()
        a = ref[~held, 3]
        corrected = training.copy()
        corrected[a == a.min(), 0] ^= True
        for x, y, alt, key, s, t in zip(
            rows,
            labels(training),
            labels(corrected),
            ("relation", "orientation"),
            (z, o),
            (raw["modifiedZ"], raw["modifiedOrientation"]),
            strict=True,
        ):
            audit_fit(x[~held], y, x[held], raw[f"{key}{j}"], s[held])
            np.testing.assert_array_equal(
                x[held] @ solve(x[~held], alt).astype(float), t[held]
            )
    for r, sel in enumerate(selected):
        for i, block in enumerate(sel.reshape(-1, 4)):
            n = sum(1 + int(k == -1) for k in block)
            length = max(widths[i])
            items = [
                length,
                n,
                length * 416,
                length * sum(8 if layer < 43 else n for layer in range(52)),
            ]
            if not np.array_equal(raw["budget"][r, i], items):
                raise ValueError("Incorrect suffix cost")

    def report(mask):
        return count(yes, full, pred, selected, z, mask)

    aggregate = report(np.ones(len(yes), bool))
    per_group = [report(ref[:, 3] == j) for j in range(24)]
    gates = {}
    for key in ("hits", "both"):
        total = np.array(aggregate[key])
        left = np.stack([total - np.array(r[key]) for r in per_group])
        gates[key] = (
            np.concatenate(([total[:, 3] - total[:, 0]], left[:, :, 3] - left[:, :, 0]))
            .min(0)
            .tolist()
        )
    new = route(raw["modifiedZ"], raw["modifiedOrientation"], probe)
    return {
        "seal": digest,
        "all": aggregate,
        "minimum": gates,
        "byGroup": per_group,
        "panels": [report(ref[:, 0] == i) for i in range(3)],
        "languages": [report(ref[:, 5] == i) for i in range(2)],
        "types": [report(ref[:, 4] == i) for i in range(2)],
        "relationHits": int(((z > 0) == (yes[:, 0] ^ yes[:, 1])).sum()),
        "orientationHits": int(((o > 0) == yes).sum()),
        "aboveThreshold": int((np.abs(o) >= 0.25).sum()),
        "aboveHits": int(((np.abs(o) >= 0.25) & ((o > 0) == yes)).sum()),
        "rowsChangedByCorrection": (new != selected).sum(axis=1).tolist(),
        "restoredFolds": 3,
        "tokenLayers": raw["budget"][:, :, 2:].sum(axis=1).tolist(),
        "pass": bool(
            aggregate["skipped"][2] >= 48 and min(gates["hits"] + gates["both"]) >= 0
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seal")
    args = p.parse_args()
    if args.seal:
        print(
            json.dumps(score(args.folder, args.seal), allow_nan=False, sort_keys=True)
        )
    else:
        io.save(args.folder / "witness.json", META, capture())
