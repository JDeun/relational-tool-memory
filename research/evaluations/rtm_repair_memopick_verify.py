"""R7845. Replay both probes from observed pairs and refit a weighted ridge control."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocalc_verify import _individual, _support
from rtm_repair_memofactor_verify import _values


def _evidence(d):
    runs = np.asarray(d["runs"])
    if runs.shape != (64, 4, 3):
        raise ValueError("Expected one history, two probes and a query")
    # R7827 indexes joint responses by the probe version. Its fourth
    # condition uses the opposite historical version for the same probe.
    h, b = np.indices((2, 2))
    implementation = np.stack((h, b, b), axis=-1)
    condition = np.stack((np.zeros_like(h), np.ones_like(h), 2 + (h != b)), axis=-1)
    counts = np.empty((64, 2, 2, 2, 3, 3, 2), dtype=np.int64)
    old = np.empty((64, 2, 2, 2, 3, 10))
    for i, j in np.ndindex(64, 2):
        rows = runs[i, [0, 1 + j, 3]]
        counts[i, j] = _support(rows)[implementation, condition, 0]
        old[i, j] = _individual(rows)[implementation, condition]
    np.testing.assert_array_equal(
        d["support"], np.stack((counts, counts[..., ::-1]), axis=4)
    )
    a, b = np.moveaxis(counts, -1, 0)
    parts = np.stack(
        (
            (a - b) / np.maximum(1, a + b),
            np.log1p(a) - np.log1p(b),
            (a > 0) * 1.0 - (b > 0),
        ),
        axis=-1,
    )
    key = np.concatenate((old, parts.reshape(*old.shape[:-1], 9)), axis=-1)
    expected = np.stack((key, -key), axis=4)
    np.testing.assert_allclose(
        _values(d["testKey"], expected.shape), expected, atol=1e-12, rtol=0
    )
    return key, counts


def _mass():
    # Forty historical/check tickets per truth, with equally likely truths.
    _, _, h, b, display = np.indices((64, 2, 2, 2, 2)).reshape(5, -1)
    truth = display[:, None] ^ np.arange(2)
    tickets = np.where(truth == h[:, None], 3, 1) * np.where(truth == b[:, None], 9, 1)
    return tickets / 80


def _ridge(d):
    x = _values(d["trainKey"], (1024, 3, 19)).reshape(1024, 57)
    mass = _mass()
    np.testing.assert_allclose(
        _values(d["trainMass"], mass.shape), mass, rtol=0, atol=1e-12
    )
    # Regress on two hard answers per display with their own probabilities.
    # Each expanded row is multiplied by sqrt(4 * mass), so the combined
    # weight per original row averages one. Identity rows add the unit penalty.
    scale = np.sqrt(4 * mass)
    rows = (x[:, None] * scale[..., None]).reshape(-1, 57)
    responses = (scale * np.array([1, -1])).ravel()
    return np.linalg.lstsq(
        np.vstack((rows, np.eye(57))), np.r_[responses, np.zeros(57)], rcond=None
    )[0]


def _controls(d):
    key, counts = _evidence(d)
    ridge = key.reshape(*key.shape[:-2], 57) @ _ridge(d)
    simple = key[..., 1:, :10] @ _values(d["coef"], (10,))
    for group in reversed(range(3)):
        # Tied support still outranks the more complex expression groups.
        present = counts[..., 1:, group, :].any(-1)
        simple = np.where(present, key[..., 1:, 10 + 3 * group], simple)
    return np.concatenate((ridge[..., None], simple), axis=-1)


def decisions(d, raw, z):
    if len(raw) != 2:
        raise ValueError("Expected Qwen and Gemma traces")
    margins = np.empty((2, 64, 2, 2, 2, 11))
    margins[..., 8:] = _controls(d)
    for index, r in enumerate(raw):
        logits = _values(r["logits"], (64, 2, 2, 2, 2, 8, 2))
        # Match each displayed answer to its canonical candidate, then
        # subtract the candidates' mean logits over the two presentations.
        canonical = (logits[..., 0, :, :] + logits[..., 1, :, ::-1]) / 2
        margins[index, ..., :8] = canonical[..., 0] - canonical[..., 1]
    votes = np.where(abs(margins) > 1e-12, np.sign(margins), 0).astype(np.int8)
    _check(
        {"margins": z["margins"], "vote": z["vote"]},
        {"margins": margins, "vote": votes},
    )
    return votes


def recount(votes):
    # Marginalize over truths after fixing the pair of observed versions.
    h_weight = np.array([[4, 3], [0, 1]])
    b_weight = np.array([[10, 9], [0, 1]])
    total = np.zeros((2, 64, 2, 11), dtype=np.int64)
    for h, b in np.ndindex(2, 2):
        signed = votes[:, :, :, h, b].sum(2)
        first = h_weight[h] * b_weight[b]
        second = h_weight[1 - h] * b_weight[1 - b]
        total += (2 + signed[..., None, :]) * first[:, None] + (
            2 - signed[..., None, :]
        ) * second[:, None]
    # Two truths, two probes, forty error tickets and half-point accuracy.
    family = total.reshape(2, 16, 4, 2, 11)
    return {
        "groups": family.sum(2) / (4 * 320),
        "overall": total.sum(1) / (64 * 320),
        "ambiguous": family[:, :, :2].sum((1, 2)) / (32 * 320),
        "summary": total.sum((1, 2)) / (64 * 2 * 320),
    }


def verify(d, raw, z, y):
    metrics = recount(decisions(d, raw, z))
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memopick_data as src

    sources = (7840, 7841, 7842, 7843, 7844)
    labels = ("data", "qwen", "gemma", "policy", "score")
    d, q, g, z, y = (
        src.io.load(src.file(n, label), src.PINS[n])
        for n, label in zip(sources, labels, strict=True)
    )
    result = verify(d, [q, g], z, y)
    meta = {
        "run": 7845,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in sources],
        "layout": "Replay all three evidence paths from the selected inputs. Refit ridge on two weighted answers per display. Recount clean and noisy scores with integer tickets over both truths and probes, including ambiguous histories.",
    }
    if save:
        src.io.save(src.file(7845, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
