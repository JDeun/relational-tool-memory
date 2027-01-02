"""R7670. Recount display votes by partitioning each language's four views."""

import numpy as np

# In canonical orientation each display orbit is a simple averaging block.
_VIEWS = (
    ((0,), (1,), (2,), (3,)),
    ((0, 3), (1, 2)),
    ((0, 2), (1, 3)),
    ((0, 1), (2, 3)),
    ((0, 1, 2, 3),),
)
_ORIENTATION = np.array([1, -1, -1, 1], np.int8)[:, None, None]


def _rebuild(margins):
    original = np.asarray(margins)
    if (
        original.shape != (2, 64, 8, 4, 18)
        or original.dtype.kind != "f"
        or not np.isfinite(original).all()
    ):
        raise ValueError("Invalid orbit margins")
    canonical = original.astype(np.float64).reshape(2, 64, 2, 4, 4, 18) * _ORIENTATION
    votes = np.empty((5,) + canonical.shape, np.int8)
    for scheme, partition in enumerate(_VIEWS):
        for subset in partition:
            mean = np.take(canonical, subset, axis=3).mean(axis=3)
            if not np.isfinite(mean).all():
                raise ValueError("Nonfinite mean margin")
            choice = (mean > 1e-12).astype(np.int8) - (mean < -1e-12).astype(np.int8)
            for display in subset:
                votes[scheme, :, :, :, display] = choice
    return (votes * _ORIENTATION).reshape(5, *original.shape)


def _totals(votes):
    # Scheme, model, family, task, language, display, world, reader.
    aligned = votes.reshape(5, 2, 16, 4, 2, 4, 4, 18) * _ORIENTATION
    disagreement = aligned.max(axis=5) != aligned.min(axis=5)
    # Once displays are undone, only equal latent rule indices give +1.
    target = np.array([1, -1, -1, 1], np.int8)[:, None]
    credit = (1 + aligned * target) / 2
    groups = credit.mean(axis=(3, 4, 5, 6))
    return {
        "expected": credit.mean(axis=(2, 3, 4, 5, 6)),
        "groups": groups,
        "language": credit.mean(axis=(2, 3, 5, 6)),
        "domain": groups.reshape(5, 2, 2, 8, 18).mean(axis=3),
        "inconsistent": disagreement.mean(axis=(2, 3, 4, 5)),
    }


def verify(x, z, y):
    votes = _rebuild(x["margins"])
    saved = np.asarray(z["vote"])
    if saved.shape != votes.shape or saved.dtype.kind != "i":
        raise ValueError("Invalid orbit vote dimensions or type")
    np.testing.assert_array_equal(votes, saved, err_msg="vote")
    totals = _totals(votes)
    for key, fresh in totals.items():
        saved = np.asarray(y[key])
        if (
            saved.shape != fresh.shape
            or saved.dtype.kind != "f"
            or not np.isfinite(saved).all()
        ):
            raise ValueError(f"Malformed {key}")
        np.testing.assert_allclose(fresh, saved, rtol=0, atol=1e-12, err_msg=key)
    return totals


def report(*, save=False):
    import rtm_repair_memonumeric_data as src
    import rtm_repair_memoorbit_policy as p

    pins = p.PINS
    x = p.io.load(src.file(7659, "policy"), pins[7659])
    z = p.io.load(p.file(7668, "policy"), pins[7668])
    y = p.io.load(p.file(7669, "score"), pins[7669])
    metadata = {
        "run": 7670,
        "registration": p.REG,
        "sources": [pins[n] for n in (7659, 7668, 7669)],
        "layout": "Partition and average canonical displays. Check votes, parity credit by family, domain and language, and disagreement including ties.",
    }
    result = verify(x, z, y)
    if save:
        p.io.save(p.file(7670, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
