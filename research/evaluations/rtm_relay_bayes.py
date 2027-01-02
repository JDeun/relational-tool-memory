"""Exact one-probe planning for a two-stage relay with a shared latent mode."""

import numpy as np


def plan(weights, probs):
    """Return P(y,z) and P(probe result=t,y,z) for each candidate row.

    weights[n,h] is the posterior over modes. Given mode h, the two A rows
    and four B rows in probs[n,h] are independent categorical variables.
    Each B row has a single value even if both A rows lead to it.
    """
    weights = np.asarray(weights, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    if (
        weights.ndim != 2
        or weights.shape[1] == 0
        or probs.shape != weights.shape + (6, 4)
    ):
        raise ValueError(
            "Expected weights [N,H] and probabilities [N,H,6,4] with H > 0"
        )
    for x in (weights, probs):
        if (
            not np.isfinite(x).all()
            or (x < 0).any()
            or not np.allclose(x.sum(axis=-1), 1.0, rtol=1e-9, atol=1e-12)
        ):
            raise ValueError("Expected finite normalized probabilities")

    a, b, q = probs[:, :, 0], probs[:, :, 1], probs[:, :, 2:]
    eye = np.eye(4)
    f = np.einsum("nhr,nhry->nhy", a, q)
    g = np.einsum("nhr,nhrz->nhz", b, q)
    # When the routes coincide replace two independent draws by one draw.
    shared = (a * b)[..., None] * q
    correction = shared.sum(axis=2)[..., :, None] * eye - np.einsum(
        "nhry,nhrz->nhyz", shared, q
    )
    before = np.einsum(
        "nh,nhyz->nyz", weights, f[..., :, None] * g[..., None, :] + correction
    )
    joint = np.empty((len(weights), 6, 4, 4, 4))
    for r in range(4):
        ar, br, qr = a[..., r], b[..., r], q[..., r, :]
        # Remove visits to r before replacing the observed row by a point mass.
        left = f - ar[..., None] * qr
        right = g - br[..., None] * qr
        both = ar * br
        diagonal = (both[..., None] * qr)[..., :, None] * eye
        joint[:, 0, r] = np.einsum(
            "nh,nhyz->nyz",
            weights,
            (ar[..., None] * qr)[..., :, None] * right[..., None, :] + diagonal,
        )
        joint[:, 1, r] = np.einsum(
            "nh,nhyz->nyz",
            weights,
            left[..., :, None] * (br[..., None] * qr)[..., None, :] + diagonal,
        )

        # Partition a B probe into neither route, first only, second only,
        # and both. Marginalize modes before choosing a response to t.
        neither = left[..., :, None] * right[..., None, :] + correction - diagonal
        neither += shared[..., r, :, None] * qr[..., None, :]
        mass = weights[..., None] * qr
        out = joint[:, 2 + r]
        out[:] = np.einsum("nht,nhyz->ntyz", mass, neither)
        first = np.einsum("nht,nhz->ntz", mass, ar[..., None] * right)
        second = np.einsum("nht,nhy->nty", mass, br[..., None] * left)
        same = np.einsum("nht,nh->nt", mass, both)
        out += first[:, :, None, :] * eye[:, :, None]
        out += second[:, :, :, None] * eye[:, None, :]
        out += same[:, :, None, None] * (eye[:, :, None] * eye[:, None, :])
    # Algebraic cancellation can leave machine-scale negative zeros.
    return np.maximum(before, 0.0), np.maximum(joint, 0.0)


def choose(before, joint, cost=0.08):
    """Optimize expected pair accuracy minus probe cost, preferring skip on ties."""
    skip = before.max(axis=(-1, -2))
    probe = joint.max(axis=(-1, -2)).sum(axis=-1) - cost
    utility = np.column_stack((skip, probe))
    return (utility >= utility.max(axis=1, keepdims=True) - 1e-12).argmax(axis=1) - 1
