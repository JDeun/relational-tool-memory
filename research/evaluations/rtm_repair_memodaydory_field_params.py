"""Export only scenario-held-out coefficients for the frozen training A order."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_corroborate import SEAL, row_order
from rtm_repair_memodaydory_field_fit import heads
from rtm_repair_memodaydory_field_run import PLANS
from rtm_repair_memodaydory_site_fit import _features, _labels, _ridge, _unit, crossfit


def _verify(actual, reference):
    if not np.isfinite(actual).all() or not np.allclose(
        actual, reference, rtol=1e-12, atol=1e-12
    ):
        raise ArithmeticError("Exported heads disagree with nested cross-fit")


def _plan(earlier, current, late, y):
    ref = heads(earlier, current, y)
    late_scores = crossfit(late, y)[0]
    x, pair = _features(current)
    delta = _unit(x - _unit(earlier))
    end = _unit(late)
    individual, same = _labels(y, y.shape)
    features = (x, delta, pair, end)
    targets = (individual, individual, same, individual)
    keys = ("level", "trend", "relation", "late")
    folds = {k: [] for k in (*keys, "scales")}
    for i in range(8):
        train = np.flatnonzero(np.arange(8) != i)
        scales = []
        for name, inputs, labels in zip(keys, features, targets, strict=True):
            weight = _ridge(inputs[train], labels[train])
            folds[name].append(weight)
            expected = late_scores if name == "late" else ref[name]
            _verify(inputs[i] @ weight, expected[i])
            if name == "level":
                _verify(weight, ref["weight"][i])
            if name == "late":
                continue

            # Independently reproduce the RMS using explicit six-scenario fits.
            inner = []
            for j in train:
                six = train[train != j]
                inner.append(inputs[j] @ _ridge(inputs[six], labels[six]))
            scales.append(np.sqrt(np.mean(np.square(inner))))
        _verify(np.asarray(scales), ref["scales"][i])
        folds["scales"].append(ref["scales"][i])
    return {name: np.stack(values) for name, values in folds.items()}


def build(states, margin, layout, truth):
    """Use physical batches, excluding the entire source scenario per pair."""
    if (
        not isinstance(states, np.ndarray)
        or states.ndim != 4
        or states.shape[:3] != (8, 52, 8)
        or states.shape[3] < 1
        or states.dtype not in (np.float32, np.float64)
        or not np.isfinite(states).all()
        or not isinstance(margin, np.ndarray)
        or margin.shape != (8, 8)
        or margin.dtype not in (np.float32, np.float64)
        or not np.isfinite(margin).all()
        or not isinstance(layout, np.ndarray)
        or layout.dtype.kind not in "iu"
        or not isinstance(truth, np.ndarray)
        or truth.shape not in ((8, 8), (8, 4, 2))
        or truth.dtype != np.bool_
    ):
        raise ValueError("Invalid training A endpoints, layout or outcomes")
    rows = row_order(layout)
    y = truth.ravel()[rows]
    # A physical batch can mix scenarios. Map each adjacent pair separately.
    source = layout // 4
    fitted = []
    for sites in PLANS:
        early, current, late = [
            states[:, j].reshape(64, -1)[rows].astype(np.float64) for j in sites
        ]
        fitted.append(_plan(early, current, late, y))
    return {k: np.stack([params[k][source] for params in fitted]) for k in fitted[0]}


def export(root, dest):
    from rtm_repair_memodaydory_site_run import expected
    from rtm_repair_memodaydory_site_score import _load, validate

    if dest.exists():
        raise FileExistsError(dest)
    raw, _ = _load(root, SEAL, expected())
    validate(raw)
    from rtm_repair_memodaydory_slope_prepare import design, targets

    layout = design(984101)[1]
    truth = targets(984101)[0].reshape(8, 8)
    params = build(raw["states"][:8], raw["margin"][:8], layout, truth)
    dest.mkdir()
    path = dest / "params.npz"
    with path.open("xb") as stream:
        np.savez(stream, **params)
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(params) or any(
            f[k].shape != v.shape
            or f[k].dtype != np.float64
            or f[k].tobytes() != v.tobytes()
            for k, v in params.items()
        ):
            raise ArithmeticError("Coefficient archive round-trip failed")
    print(io.sha(path))


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
