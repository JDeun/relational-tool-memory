"""R8386. Freeze the two-question delivery tree without current SQL answers."""

import numpy as np
import rtm_repair_memodaypair_data as data
from rtm_repair_memodaypair_plan import plan
from rtm_repair_memomatrix_policy import ARMS as PREVIOUS_ARMS
from rtm_repair_memomatrix_policy import _store

ARMS = (*PREVIOUS_ARMS[:9], "oracle")


def _bounds(oracle, mass):
    """Integrate posterior MAP accuracy before rounding to the stored dtype."""
    n = len(oracle)
    if oracle.shape != (n, 21, 4, 4) or mass.shape != (n, 4, 4):
        raise ValueError("Expected 21 posterior branches and 16 receipt masses")
    for values in (oracle, mass):
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid posterior or receipt probability")
    np.testing.assert_allclose(oracle.sum(-1), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mass.sum((1, 2)), 1, rtol=0, atol=1e-12)
    both = oracle[:, 5:].reshape(n, 4, 4, 4, 4)
    one = oracle[:, 1:5]
    prior = oracle[:, 0]
    first_mass = mass.sum(axis=2)
    np.testing.assert_allclose(
        np.einsum("nrs,nrstd->nrtd", mass, both),
        one * first_mass[:, :, None, None],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.einsum("nr,nrtd->ntd", first_mass, one), prior, rtol=0, atol=1e-12
    )
    bound = np.column_stack(
        (
            (both.max(-1).mean(-1) * mass).sum((1, 2)),
            (one.max(-1).mean(-1) * first_mass).sum(axis=1),
            prior.max(-1).mean(-1),
        )
    )
    if (np.diff(bound, axis=1) > 1e-12).any():
        raise AssertionError("A receipt reduced conditional expected MAP accuracy")
    return bound.mean(axis=0)


def freeze(a, h, logits):
    """All model outputs and three public controls for every possible branch."""
    n = len(a)
    if not n or len(logits) != 2:
        raise ValueError("Expected a nonempty panel with two backbones")
    tree = plan(a, h)
    oracle = tree["oracle"]
    mass = tree["mass"]
    ceiling = _bounds(oracle, mass)
    p = np.empty((2, n, 21, 4, len(ARMS), 4), dtype=np.float32)
    for j, raw in enumerate(logits):
        if (
            raw.shape != (n, 21, 4, 7, 4)
            or raw.dtype.kind != "f"
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Expected finite logits for 21 branches and 7 arms")
        ex = np.exp(raw.astype(float) - raw.max(axis=-1, keepdims=True))
        p[j, ..., :7, :] = _store(ex / ex.sum(axis=-1, keepdims=True), raw)
    eye = np.eye(4)
    p[..., 7, :] = eye[h[:, 4:]][:, None]
    mode = eye[a[:, :, 4:]].sum(axis=1).argmax(axis=-1)
    p[..., 8, :] = eye[mode][:, None]
    p[..., 9, :] = _store(oracle, oracle)
    np.testing.assert_allclose(p.sum(-1, dtype=float), 1, rtol=0, atol=2e-7)
    return {
        "first": tree["first"],
        "second": tree["second"],
        "mass": mass,
        "ceiling": ceiling,
        "p": p,
    }


def report():
    public = data.read(8383)
    if len(public["a"]) != 1024:
        raise ValueError("R8383 requires 1024 public profiles")
    logits = [data.read(n)["logits"] for n in (8384, 8385)]
    frozen = freeze(public["a"], public["h"], logits)
    for key in ("first", "second"):
        np.testing.assert_array_equal(frozen[key], public[key])
    return {
        "run": 8386,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8383, 8384, 8385)],
        "models": data.MODELS,
        "arms": ARMS,
        "layout": (
            "Model, profile, branch, target SKUs 4 through 7, arm, day code. "
            "Prior branch 0, first receipt r at 1+r, both at 5+4*r+s. "
            "Ties select the first day. Float32 top collisions are lowered by one ULP."
        ),
        "mass": "Joint probability of first and second receipts under the selected tree.",
        "ceiling": "Expected MAP accuracy with both receipts, one receipt, and no receipts.",
    }, frozen


if __name__ == "__main__":
    data.io.save(data.file(8386, "policy"), *report())
