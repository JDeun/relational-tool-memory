"""Independent distillation replay from three historical first-view panels."""

import numpy as np
import rtm_repair_memodaygain_data as gain
import rtm_repair_memodayselect_data as select
import rtm_repair_memodaystop_data as stop

_HISTORY = ((select, 8584), (gain, 8600), (stop, 8614))
_PENALTIES = (1.0, 0.01, 10.0)


def _rows(marked, pairs, target):
    """Resolve the source independently on every order, including duplicate rows."""
    if (
        marked.shape != (256,)
        or marked.dtype.kind != "U"
        or pairs.shape != (32, 2)
        or target.shape != (256, 32)
        or pairs.dtype.kind not in "iu"
        or target.dtype.kind not in "iu"
        or pairs.min() < 0
        or pairs.max() > 7
        or (pairs[:, 0] == pairs[:, 1]).any()
    ):
        raise ValueError("Invalid prompt or day panel")
    old = (target == pairs[:, 0]).all(1)
    supplier = (target == pairs[:, 1]).all(1)
    if not (old ^ supplier).all():
        raise ValueError("All 32 orders must resolve to the same source")
    first = {}
    for i, text in enumerate(marked):
        original = first.setdefault(text, i)
        if not text or old[original] != old[i]:
            raise ValueError("Inconsistent labels for a repeated prompt")
    if len(first) != 128 or not (np.unique(marked, return_counts=True)[1] == 2).all():
        raise ValueError("Expected exactly two arrivals of each distinct prompt")
    rows = np.array(list(first.values()), dtype=np.int64)
    return rows, np.where(old[rows], 1.0, -1.0)


def _matrix(values, rows, width):
    x = np.asarray(values)
    if x.shape != (rows, width) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected finite aligned floating-point activations")
    return x.astype(np.float64, copy=False)


def _history(name, width):
    seen = set()
    prompts = set()
    h, f, outputs, selected = [], [], [], []
    for data, base in _HISTORY:
        public = data.read(base)
        raw = data.read(base + 2 + data.MODELS.index(name))
        rows, y = _rows(
            public["marked"], data.read(base + 1)["test"], data.read(base + 5)["target"]
        )
        unique = set(public["marked"])
        originals = set(public["prompts"])
        if (
            len(originals) != 256
            or originals & prompts
            or unique & (seen | set(public["train"]))
        ):
            raise ValueError("Overlapping historical prompts")
        seen.update(unique)
        prompts.update(originals)
        selected.append(rows)
        h.append(_matrix(raw["single_h"], 384, width)[128 + rows])
        f.append(_matrix(raw["single_final"], 384, width)[128 + rows])
        margins = _matrix(raw["dual"][:, 0, :], 3, 256)[:, rows].T
        teacher = np.tanh(margins / 2)
        outputs.append(np.column_stack(((y[:, None] + teacher) / 2, y, teacher)))
    return np.vstack(h), np.vstack(f), np.vstack(outputs), np.stack(selected)


def _kernels(train, query):
    # Cosine kernels exactly reproduce row normalization. A centered zero
    # vector has zero inner product with every other example.
    stacked = np.vstack((train, query))
    norms = np.linalg.norm(stacked, axis=1)
    scale = np.outer(norms, norms[: len(train)])
    product = stacked @ train.T
    kernel = np.divide(product, scale, out=np.zeros_like(product), where=scale > 0)
    # Subtract the *training* feature mean from both arguments. No query
    # contributes to the fit or to another query's prediction.
    kernel -= kernel[: len(train)].mean(0)
    kernel -= kernel.mean(axis=1, keepdims=True)
    return kernel


def _spectral(h, f, outputs, query_h, query_final):
    """Solve the regularized kernel system in its eigenbasis, leaving a free bias."""
    centers = np.stack((h.mean(0), f.mean(0)))
    a = _kernels(h - centers[0], query_h - centers[0])
    b = _kernels(f - centers[1], query_final - centers[1])
    mean = outputs.mean(0)
    n = len(outputs)
    scores = []
    # Concatenating the two unit features with scale 1/sqrt(2) averages kernels.
    for kernel in ((a + b) * 0.5, a, b):
        values, basis = np.linalg.eigh(kernel[:n])
        left = kernel[n:] @ basis
        right = basis.T @ (outputs - mean)
        scores.append(
            [
                left @ (right / (values[:, None] + penalty)) + mean
                for penalty in _PENALTIES
            ]
        )
    return np.asarray(scores), centers


def rebuild(name, query_h, query_final):
    """Return joint, H and final scores over three penalties and seven labels."""
    shape = np.shape(query_h)
    if name not in ("qwen", "gemma") or len(shape) != 2 or shape[1] == 0:
        raise ValueError("Unknown backbone or invalid query shape")
    a, b = (_matrix(q, 256, shape[1]) for q in (query_h, query_final))
    h, f, outputs, rows = _history(name, shape[1])
    score, centers = _spectral(h, f, outputs, a, b)
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite historical prediction")
    return {"score": score, "centers": centers, "rows": rows}
