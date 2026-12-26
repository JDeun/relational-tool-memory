"""R8262. Replay a separate nearest-record inversion for every test wording."""

import numpy as np
from rtm_repair_memodispute_checkdirect import _states, checkdirect
from rtm_repair_memodispute_replay import _normalize, _profiles
from rtm_repair_memofollow_verify import direct_scores, signed


def _coeff(cosine, labels, profiles, choice):
    """Condition both answer branches on the probe selected before inversion."""
    mass = np.exp(16 * (cosine - cosine.max(axis=1, keepdims=True)))
    response = labels[:, choice].T
    weights = np.stack((mass, mass * (response == 0), mass * (response == 1)), axis=1)
    weights /= weights.sum(axis=2, keepdims=True)
    return weights @ profiles


def _degenerate(raw, unit):
    """Correct the unit-length kernel shortcut in direct_scores for zero norms."""
    transfers = {}
    for vectors, offset, gammas in ((unit, 0, (1, 4, 16)), (raw, 7, (4,))):
        if np.all(vectors.any(axis=1)):
            continue
        train = vectors[:128]
        gram = vectors @ train.T

        def ridge(kernel, penalty):
            return np.linalg.solve(
                kernel[:128] + penalty * np.eye(128), kernel[128:].T
            ).T

        # A nearly zero centered vector is zero by convention. Avoid letting
        # rounding noise determine its neighbors or its linear regression.
        if offset == 0:
            sim = gram[128:]
            for j, k in enumerate((1, 5)):
                gap = sim - np.sort(sim, axis=1)[:, [-k]]
                above = gap > 1e-12
                tied = np.abs(gap) <= 1e-12
                remainder = (k - above.sum(axis=1)) / tied.sum(axis=1)
                transfers[j] = (above + tied * remainder[:, None]) / k
            transfers[2] = ridge(gram, 0.1)
            transfers[3] = ridge(gram, 1.0)
        norm2 = (vectors * vectors).sum(axis=1)
        distance = np.maximum(0, (norm2[:, None] + norm2[None, :128]) * 0.5 - gram)
        for j, gamma in enumerate(gammas):
            transfers[(4 if offset == 0 else 10) + j] = ridge(
                np.exp(-gamma * distance), 0.1
            )
    return transfers


def replay(emb, bits, train, choice):
    """Return the changed record IDs, eight signed peaks and 24 paired readers."""
    emb, bits, train, choice = map(np.asarray, (emb, bits, train, choice))
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or not emb.shape[1]
        or emb.dtype.kind != "f"
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Expected 256 finite embedding vectors")
    states = _states(bits, train, choice)
    canonical = np.take_along_axis(train, states[:128].argsort(axis=1), axis=1)
    profiles = _profiles(canonical)
    raw = _normalize(emb.astype(np.float64))
    centered = raw - raw[:128].mean(axis=0)
    unit = _normalize(centered)
    unit[np.linalg.norm(centered, axis=1) <= 1e-12] = 0
    cosine = unit[128:] @ unit[:128].T
    index = (cosine >= cosine.max(axis=1, keepdims=True) - 1e-12).argmax(axis=1)
    adjust = _degenerate(raw, unit)
    basis = signed(bits)[128:]
    peak = np.empty((128, 4, 2), np.float64)
    direct = np.empty((128, 2, 8, 24), np.float64)
    for record in np.unique(index):
        rows = np.flatnonzero(index == record)
        changed = train.copy()
        changed[record] = 1 - changed[record]
        labels = canonical.copy()
        labels[record] = 1 - labels[record]
        coeff = profiles.copy()
        coeff[record] *= -1
        for axis, sign in np.ndindex(4, 2):
            pool = np.flatnonzero(coeff[:, axis] == 2 * sign - 1)
            if not len(pool):
                raise ValueError("Inversion removed the last example of a signed rule")
            peak[rows, axis, sign] = cosine[np.ix_(rows, pool)].max(axis=1)

        weights = _coeff(cosine, labels, coeff, choice)
        margins = direct_scores(
            {"bits": bits, "train": changed}, raw, np.zeros((256, 4))
        )[..., 1:]
        for column, matrix in adjust.items():
            margins[..., column] = np.einsum("nsf,nf->ns", basis, matrix @ coeff)
        margins[np.abs(margins) <= 1e-12] = 0
        verified = checkdirect(emb, bits, changed, choice, weights, margins)
        direct[rows] = verified[rows]
    return {"index": index, "peak": peak, "direct": direct}
