"""R8380. Freeze both probe trees using only public profiles and stored logits."""

import numpy as np
import rtm_repair_memomatrix_data as data
from rtm_repair_memomatrix_bayes import adaptive, posterior

ARMS = (
    "internal",
    "external",
    "direct",
    "off",
    "noEpisode",
    "noRelation",
    "fixed",
    "oldCopy",
    "columnMode",
    "trainBayes",
    "testBayes",
)


def _store(prob, scores):
    """Keep true top ties and avoid adding new ties when casting to float32."""
    rounded = prob.astype(np.float32)
    tied = rounded == rounded.max(-1, keepdims=True)
    lower = tied & (scores < scores.max(-1, keepdims=True))
    rounded[lower] = np.nextafter(rounded[lower], np.float32(0))
    np.testing.assert_array_equal(rounded.argmax(-1), scores.argmax(-1))
    return rounded


def _predictions(logits, n):
    if (
        logits.shape != (n, 2, 5, 6, 7, 4)
        or logits.dtype.kind != "f"
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected finite four-day logits for every probe and branch")
    ex = np.exp(logits.astype(np.float64) - logits.max(-1, keepdims=True))
    return _store(ex / ex.sum(-1, keepdims=True), logits)


def _controls(a, h, probe):
    n = len(a)
    days = np.eye(4)
    copy = days[h[:, 2:]]
    mode = days[days[a[:, :, 2:]].sum(1).argmax(-1)]
    controls = np.empty((n, 2, 5, 6, 4, 4), dtype=np.float32)
    controls[..., 0, :] = copy[:, None, None]
    controls[..., 1, :] = mode[:, None, None]
    mass = np.empty((n, 2, 4), dtype=np.float64)
    bounds = np.empty((n, 2, 2), dtype=np.float64)
    for item in (0, 1):
        ask = np.full(n, item)
        train, _ = posterior(a, h, ask, shared=False)
        test, receipt = posterior(a, h, ask, shared=True)
        controls[:, item, ..., 2, :] = _store(train, train)
        controls[:, item, ..., 3, :] = _store(test, test)
        mass[:, item] = receipt
        # The shared-retention law changes the information from a reply,
        # but every single target and receipt has the same prior marginal.
        np.testing.assert_allclose(train[:, 0], test[:, 0], atol=1e-12, rtol=0)
        prior = test[:, 0]
        marginal = np.einsum("nr,nrtd->ntd", receipt, test[:, 1:])
        np.testing.assert_allclose(marginal, prior, atol=1e-12, rtol=0)
        best = test.max(-1).mean(-1)
        bounds[:, item, 0] = best[:, 0]
        bounds[:, item, 1] = (receipt * best[:, 1:]).sum(-1)
    np.testing.assert_array_equal(controls[:, 0, 0], controls[:, 1, 0])
    np.testing.assert_allclose(mass.sum(-1), 1, atol=1e-12, rtol=0)
    if (bounds[:, :, 1] + 1e-12 < bounds[:, :, 0]).any():
        raise AssertionError("Conditioning reduced the expected Bayes optimum")
    ceiling = np.stack((bounds[:, 0], bounds[np.arange(n), probe])).mean(1)
    return controls, mass, ceiling


def freeze(a, h, logits):
    """Combine the seven learned or ablated outputs with four shared controls."""
    n = len(a)
    if not n or len(logits) != 2:
        raise ValueError("Expected a nonempty panel and both model families")
    probe = adaptive(a, h)
    controls, mass, ceiling = _controls(a, h, probe)
    p = np.empty((2, n, 2, 5, 6, len(ARMS), 4), dtype=np.float32)
    for model, outputs in enumerate(logits):
        p[model, ..., :7, :] = _predictions(outputs, n)
    p[..., 7:, :] = controls
    np.testing.assert_allclose(p.sum(-1, dtype=np.float64), 1, atol=2e-7, rtol=0)
    return {"probe": probe, "p": p, "mass": mass, "ceiling": ceiling}


def report():
    public = data.read(8377)
    if len(public["a"]) != 1024:
        raise ValueError("R8377 must contain 1024 public profiles")
    logits = [data.read(n)["logits"] for n in (8378, 8379)]
    return {
        "run": 8380,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8377, 8378, 8379)],
        "models": data.MODELS,
        "arms": ARMS,
        "layout": (
            "Model, profile, probe, branch (none then day codes 0 through 3), "
            "target SKU 2 through 7, arm, day code. Copy and column mode are "
            "point forecasts. Top ties select the lowest day code. Float32 "
            "rounding collisions below the maximum are lowered by one ULP."
        ),
        "probe": "Maximize expected mean top-one accuracy under independent retention.",
        "mass": "Shared-retention receipt probabilities by profile and probe.",
        "ceiling": (
            "Expected Bayes accuracy under shared retention. Rows use fixed probe "
            "zero and the training-law probe. Columns are before and after receipt. "
            "The test-law predictor is an information bound for each probe policy."
        ),
    }, freeze(public["a"], public["h"], logits)


if __name__ == "__main__":
    data.io.save(data.file(8380, "policy"), *report())
