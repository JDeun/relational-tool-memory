"""Independent receipt, language and leave-one-out checks for R8167."""

import numpy as np
import rtm_repair_memofollow_en as en
import rtm_repair_memofollow_ko as ko


def _binary(values, shape, name):
    if (
        values.shape != shape
        or values.dtype.kind not in "biu"
        or not np.isin(values, (0, 1)).all()
    ):
        raise ValueError(name)


def _states(bits):
    _binary(bits, (256, 8, 5), "bits")
    main = bits[..., 0] != bits[..., 1]
    partner = bits[..., 2] != bits[..., 3]
    seven = bits[..., 4] == 1
    # Any bijective state numbering is sufficient for the coverage check.
    index = main.astype(int) + 2 * partner + 4 * seven
    if not (np.sort(index, axis=1) == np.arange(8)).all():
        raise ValueError("Expected all eight states for each condition")
    return seven, main, partner


def validate(d):
    """Reconstruct both label panels independently and return the southern one."""
    bits = d["bits"]
    seven, main, partner = _states(bits)
    for name in ("transport", "lane", "language"):
        _binary(d[name], (256,), name)
    for name in ("train", "target"):
        _binary(d[name], (128, 8), name)
    for name, limit in (("group", 16), ("kind", 8)):
        x = d[name]
        if (
            x.shape != (256,)
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x >= limit).any()
        ):
            raise ValueError(name)
    if d["conditions"].shape != (256,):
        raise ValueError("conditions")
    if not (bits[..., [0, 2]] == bits[:, :1, [0, 2]]).all():
        raise ValueError("Each sentence needs fixed previous receipts")
    if "steps" in d:
        steps = d["steps"]
        if steps.shape != (128, 16) or steps.dtype.kind not in "iu":
            raise ValueError("steps")
        for epoch in steps.reshape(2, 1024):
            np.testing.assert_array_equal(
                np.sort(epoch), np.arange(1024), err_msg="steps"
            )

    # Site is implicit in the archived schema. Identify each row by text
    # within its own split, rather than trusting its archived condition ID.
    lookup = {}
    for panel, site in (("TRAIN", "north"), ("TEST", "south")):
        for lang, resource in enumerate((en, ko)):
            for family, wording in enumerate(getattr(resource, panel)):
                for kind, text in enumerate(wording):
                    lookup[text] = (site, lang, 8 * lang + family, kind)
    if len(lookup) != 256 or set(d["conditions"]) != set(lookup):
        raise ValueError("Expected every English and Korean condition once")
    rows = [lookup[text] for text in d["conditions"]]
    site, language, group, kind = zip(*rows, strict=True)
    np.testing.assert_array_equal(
        site, ["north"] * 128 + ["south"] * 128, err_msg="site"
    )
    if "site" in d:
        np.testing.assert_array_equal(d["site"], site, err_msg="site")
    for name, expected in (("language", language), ("group", group), ("kind", kind)):
        np.testing.assert_array_equal(d[name], expected, err_msg=name)

    predicates = (
        seven,
        ~seven,
        main,
        ~main,
        partner,
        ~partner,
        main == partner,
        main != partner,
    )
    labels = np.array(
        [predicates[k][row] for row, k in enumerate(kind)], dtype=np.int64
    )
    np.testing.assert_array_equal(d["train"], labels[:128], err_msg="train")
    np.testing.assert_array_equal(d["target"], labels[128:], err_msg="target")
    return labels[128:]


def _unit(x):
    # Scaling before the norm also handles large finite vector entries.
    peak = np.max(np.abs(x), axis=1, keepdims=True)
    scaled = x / np.where(peak == 0, 1, peak)
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    return scaled / np.where(norm == 0, 1, norm)


def replay(emb, bits, train):
    """Refit 128 reduced ridge systems plus one full training-only system."""
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or emb.shape[1] == 0
        or emb.dtype.kind != "f"
        or not np.isfinite(emb).all()
    ):
        raise ValueError("emb")
    _binary(train, (128, 8), "train")
    quantities, primary, partner = _states(bits)
    signs = np.where(np.stack((quantities, primary, partner), axis=2)[:128], 1.0, -1.0)
    interaction = signs[..., 1:2] * signs[..., 2:3]
    basis = np.concatenate((signs, interaction), axis=2)
    response = (basis * (2.0 * train[..., None] - 1)).mean(axis=1)

    vectors = _unit(emb.astype(np.float64, copy=False))
    centered = vectors - vectors[:128].mean(axis=0)
    centered[np.linalg.norm(centered, axis=1) <= 1e-12] = 0
    vectors = _unit(centered)
    gram = vectors @ vectors[:128].T
    ridge = gram[:128] + 0.1 * np.eye(128)
    prediction = np.empty((256, 4), dtype=np.float64)
    prediction[128:] = gram[128:] @ np.linalg.solve(ridge, response)
    # Keep the same unsupervised center while excluding the held-out
    # target explicitly from both the solve and the evaluation kernel.
    for held in range(128):
        keep = np.arange(128) != held
        coef = np.linalg.solve(ridge[np.ix_(keep, keep)], response[keep])
        prediction[held] = gram[held, keep] @ coef
    return prediction
