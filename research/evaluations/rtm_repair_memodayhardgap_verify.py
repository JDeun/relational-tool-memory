"""R9583. Check exploratory hard-choice gaps using two independent count matrices."""

import numpy as np


def frequencies(rng, size, draws):
    samples = rng.integers(size, size=(draws, size))
    return np.stack([np.bincount(row, minlength=size) for row in samples]).astype(float)


def panel_check(values, seed, draws=4096):
    """Use the same two resamples across models, cache regimes and direct controls."""
    if (
        values.ndim != 5
        or values.shape[:3] != (2, 5, 2)
        or values.shape[3] == 0
        or values.shape[4] < 2
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected model, reader, cache, history and context axes")
    n, k = values.shape[-2:]
    rng = np.random.default_rng(seed)
    hist = frequencies(rng, n, draws)
    cases = frequencies(rng, k, draws)
    delta = (values[:, 0:1].astype(float) - values[:, 1:]).swapaxes(1, 2)
    gap = delta.sum(-1).mean(-1)
    # A zero diagonal removes each context in turn.
    drop = delta.mean(-2) @ ((1 - np.eye(k)) * k / (k - 1))
    samples = np.empty((*gap.shape, draws))
    for idx in np.ndindex(gap.shape):
        samples[idx] = ((hist @ delta[idx]) * cases).sum(-1) / n

    def interval(x):
        return np.moveaxis(np.percentile(x, [2.5, 97.5], axis=-1), 0, -1)

    return {
        "gap": gap,
        "drop": drop,
        "draws": samples,
        "bounds": interval(samples),
        "bestBounds": interval(samples.min(-2)),
        "lowestDrop": drop.min((-2, -1)),
    }


def verify(context, result):
    if context.shape != (2, 2, 5, 2, 7, 512, 16):
        raise ValueError("Unexpected R9580 context shape")
    panels = [panel_check(context[i, :, :, :, 0], 958201 + i) for i in range(2)]
    expected = {key: np.stack([p[key] for p in panels]) for key in panels[0]}
    for key, x in expected.items():
        np.testing.assert_array_equal(result[key].shape, x.shape)
        np.testing.assert_allclose(result[key], x, atol=1e-9, rtol=0, equal_nan=False)
    return {
        "reproduced": np.asarray(True),
        "bestBounds": expected["bestBounds"],
        "lowestDrop": expected["lowestDrop"],
    }


def report():
    import rtm_repair_memodayhardgap_score as m

    checked = verify(m.r.read(9580)["context"], m.read(9582))
    return {
        "run": 9583,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9580, 9582)],
        "layout": "Exploratory paired hard-choice gaps, leave-one-context-out rescaling and per-draw strongest direct reader. Independent history and context multiplicity matrices.",
    }, checked


if __name__ == "__main__":
    import rtm_repair_memodayhardgap_score as m

    m.io.save(m.file(9583, "verify"), *report())
