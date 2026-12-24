"""Independent distribution replay and the field/whole-report diameter bound."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_fieldcheck import reference
from rtm_repair_memodaydory_fieldtrial import fixtures, metadata


def _error(x, y):
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite value or shape mismatch")
    return float(np.max(np.abs(x - y)))


def summary(p, v, spans):
    """Per field: original mass and conditional mean from a full attention row."""
    steps = np.arange(p.shape[2])
    mask = (steps >= spans[..., 0, None]) & (steps <= spans[..., 1, None])
    if np.any(mask.sum((1, 2)) > 1):
        raise ValueError("Shared field token")
    mass = np.einsum("bht,bfst->bhfs", p, mask)
    if not np.all(mass > 0):
        raise ValueError("Bound requires nonvanishing mass in these toy examples")
    means = np.einsum("bht,bfst,bhtd->bhfsd", p, mask, v) / mass[..., None]
    return mass, means, mask


def identity(mass, means, alpha):
    scale = mass.sum(2)
    weights = mass / scale[:, :, None, :]
    diff = weights[..., 1] - weights[..., 0]
    g = (
        alpha * scale[:, :, None, 1, None] * means[:, :, :, 0]
        - (1 - alpha) * scale[:, :, None, 0, None] * means[:, :, :, 1]
    )
    diam = np.linalg.norm(g[:, :, :, None] - g[:, :, None, :], axis=-1).max((2, 3))
    return (diff[..., None] * g).sum(2), np.abs(diff).sum(-1) * diam / 2


def replay(policy, args, row):
    dtype = args[0].numpy().dtype
    tol = 1e-5 if dtype == np.float32 else 1e-10
    q, k, v, spans, last, alpha = (
        x.numpy().astype(np.float64) if x.is_floating_point() else x.numpy()
        for x in args
    )
    base = (len(q), q.shape[1])
    shapes = {
        k: (*base, q.shape[3])
        for k in ("change", "rolled", "whole", "original", "restored")
    }
    shapes["mass"] = (*base, spans.shape[1], 2)
    if set(row) != set(shapes) or any(
        row[k].dtype != dtype or row[k].shape != s for k, s in shapes.items()
    ):
        raise ValueError("Unexpected capture")
    np.testing.assert_array_equal(row["original"], row["restored"], strict=True)
    value = np.repeat(v, q.shape[1] // k.shape[1], axis=1)
    perm = spans.copy()
    perm[:, :, 1] = spans[:, np.arange(spans.shape[1]) - 1, 1]
    whole = np.stack([spans[..., 0].min(1), spans[..., 1].max(1)], axis=-1)[:, None]
    errors = {}
    for key, group, prob in (
        ("rolled", perm, alpha),
        ("whole", whole, alpha.mean(1, keepdims=True)),
        ("change", spans, alpha),
    ):
        change, before, after = reference(q, k, v, group, last, prob)
        mass, means, mask = summary(before, value, group)
        after_mass = np.einsum("bht,bfst->bhfs", after, mask)
        expected = mass.sum(-1) * prob[:, None, :]
        outside = ~mask.any((1, 2))[:, None, :]
        errors[key] = max(
            _error(change, row[key]),
            _error(mass.sum(-1), after_mass.sum(-1)),
            _error(after_mass[..., 0], expected),
            _error(before * outside, after * outside),
            _error(after.sum(-1), np.ones(base)),
        )
    errors["mass"] = _error(mass, row["mass"])
    errors["original"] = _error(
        np.einsum("bht,bhtd->bhd", before, value), row["original"]
    )
    if policy != "mixed":
        expected, limit = identity(mass, means, alpha[0, 0])
        diff = row["change"].astype(float) - row["whole"]
        errors["formula"] = _error(diff, expected)
        norm = np.linalg.norm(diff, axis=-1)
        errors["bound"] = float(np.maximum(norm - limit, 0).max())
        if spans.shape[1] == 2:
            errors["tight"] = _error(norm, limit)
    if max(errors.values()) > tol:
        raise ArithmeticError(f"Field audit failed {errors}")
    return errors


def verify(folder, digest):
    from rtm_repair_memodaydory_fieldgrid import grid

    path = folder / "field.json"
    raw = io.load(path, digest)
    config = json.loads(path.read_text())
    if any(config.get(k) != v for k, v in metadata().items()):
        raise ValueError("Foreign registration")
    report = {
        "seal": digest,
        "cases": 0,
        "maxError": {},
        "restored": 0,
        "common": 0,
        "twoFields": 0,
        "sensitive": 0,
    }
    for i, (policy, args) in enumerate(fixtures()):
        prefix = f"{i}_"
        row = {
            key[len(prefix) :]: raw.pop(key)
            for key in list(raw)
            if key.startswith(prefix)
        }
        err = replay(policy, args, row)
        summary = report["maxError"].setdefault(str(row["mass"].dtype), {})
        for key, value in err.items():
            summary[key] = max(value, summary.get(key, 0.0))
        report["cases"] += 1
        report["restored"] += 1
        report["common"] += int("formula" in err)
        report["twoFields"] += int("tight" in err)
        report["sensitive"] += int(_error(row["rolled"], row["change"]) > 1e-5)
    if raw or (report["cases"], report["common"], report["twoFields"]) != (64, 48, 24):
        raise ValueError("Unaccounted cases")
    return {**report, "scalar": grid()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("digest")
    a = p.parse_args()
    print(json.dumps(verify(a.folder, a.digest), allow_nan=False, sort_keys=True))
