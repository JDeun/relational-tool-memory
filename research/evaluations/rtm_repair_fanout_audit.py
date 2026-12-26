"""R6730. Verify both 257-state readers using paired base-four indices."""

from fractions import Fraction

import numpy as np


def _priors():
    # Encode the four source indices in one byte, most significant source first.
    rows = []
    for i in range(256):
        a, b, c, d = ((i >> shift) & 3 for shift in (6, 4, 2, 0))
        if (a, b, c, d) == (0, 1, 2, 3):
            rows.append((0.85, 0.85))
            continue
        preserve = a % 2 == c % 2 == 0 and b % 2 == d % 2 == 1
        service = preserve and b == a + 1 and d == c + 1
        swaps = preserve and a != c and b != d
        share = Fraction(10, 255)
        if service:
            share += Fraction(35, 3)
        if swaps:
            share += Fraction(35, 3)
        if preserve:
            share += Fraction(20, 15)
        rows.append((0.115 / 255, float(Fraction(115, 100000) * share)))
    rows.append((0.035, 0.035))
    result = np.array(rows).T
    np.testing.assert_allclose(result.sum(1), 1, rtol=0, atol=1e-14)
    return result


def check(seen, flip, reply, codes, prior):
    """Reconstruct both service MAP codes before consuming each shared receipt."""
    seen, flip, reply, codes, prior = map(np.asarray, (seen, flip, reply, codes, prior))
    if (
        seen.ndim != 4
        or not seen.size
        or seen.shape[-1] != 4
        or flip.shape != (5, *seen.shape[:-1])
        or reply.shape != flip.shape
        or codes.shape != (2, *flip.shape, 2)
        or prior.shape != (2, 257)
        or prior.dtype.kind != "f"
        or not np.isfinite(prior).all()
        or seen.dtype.kind not in "bui"
        or flip.dtype.kind != "i"
        or reply.dtype.kind not in "bui"
        or codes.dtype.kind not in "iu"
        or not np.isin(seen, [0, 1]).all()
        or not np.isin(flip, np.arange(-1, 4)).all()
        or not np.isin(reply, [0, 1]).all()
        or not np.isin(codes, np.arange(4)).all()
    ):
        raise ValueError("Invalid fanout replay inputs")
    initial = _priors()
    np.testing.assert_allclose(prior, initial, atol=1e-14, rtol=0)
    families, paths, length, _ = seen.shape
    n = families * paths
    x = seen.reshape(n, length, 4)
    choice = flip.reshape(5, n, length)
    bit = reply.reshape(5, n, length)
    saved = codes.reshape(2, 5, n, length, 2)
    errors = np.zeros((2, 5, n), dtype=int)
    left, right = divmod(np.arange(16), 4)
    for begin in range(0, n, 32):
        block = slice(begin, min(n, begin + 32))
        size = block.stop - begin
        p = np.broadcast_to(initial[:, None, None], (2, 5, size, 257)).copy()
        # Each service has 16 possible ordered source pairs. Rows of this
        # matrix identify the first service, columns the second.
        joint = p[..., :256].reshape(2, 5, size, 16, 16)
        for t in range(length):
            row = x[block, t]
            key = row[:, left] * 2 + row[:, right]
            bins = key[..., None] == np.arange(4)
            for service in (0, 1):
                marginal = joint.sum(axis=-1 - service)
                mass = np.einsum("kwbi,bic->kwbc", marginal, bins)
                mass += p[..., 256, None] * 0.25
                best = (mass.max(-1, keepdims=True) - mass <= 1e-12).argmax(-1)
                errors[:, :, block] += best != saved[:, :, block, t, service]

            # Only now apply the intervention and read the single paid bit.
            sent = row ^ (choice[:, block, t, None] == np.arange(4))
            src = (left, right)[t % 2]
            match = sent[..., src] == bit[:, block, t, None]
            likelihood = np.where(match, 0.99, 0.01)
            if t % 4 < 2:
                joint *= likelihood[..., None]
            else:
                joint *= likelihood[..., None, :]
            p[..., 256] *= 0.5
            p /= p.sum(-1, keepdims=True)
            p *= 31 / 32
            p += initial[:, None, None] / 32
    if errors.any():
        raise ValueError(f"Fanout service code mismatches: {errors.sum()}")
    return {"mismatch": errors.reshape(2, 5, families, paths)}
