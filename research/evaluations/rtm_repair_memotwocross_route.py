"""Bind two public account descriptions using the frozen R8401 roles."""

import re

import numpy as np

_ACCOUNT = re.compile(r"(?<![a-zA-Z0-9])(?:K17|M42)(?![a-zA-Z0-9])")


def _events(rows):
    """Index each ordered event pair and reference independently of its action."""
    if rows.shape != (768, 4) or rows.dtype.kind != "U":
        raise ValueError("Expected the structured R8398 request table")
    prefixes = {}
    first = np.empty(768, dtype=np.int8)
    for i, (a, b, ref, action) in enumerate(rows):
        ids = [_ACCOUNT.findall(s) for s in (a, b)]
        if (
            any(len(matches) != 1 for matches in ids)
            or ids[0] == ids[1]
            or not ref.strip()
            or not action.strip()
        ):
            raise ValueError(
                "Expected two unique account IDs, a reference and an action"
            )
        first[i] = int(ids[0][0] == "M42")
        prefixes.setdefault((a, b, ref), []).append(i)
    if len(prefixes) != 384 or any(len(pair) != 2 for pair in prefixes.values()):
        raise ValueError(
            "Expected two actions for every unique event and reference prefix"
        )
    twins = np.array(list(prefixes.values()), dtype=np.int64)
    if (rows[twins[:, 0], 3] == rows[twins[:, 1], 3]).any():
        raise ValueError("Duplicate full prompt")
    representative = np.empty(768, dtype=np.int64)
    mirror = np.empty_like(representative)
    for (a, b, ref), pair in prefixes.items():
        swapped = prefixes.get((b, a, ref))
        if swapped is None:
            raise ValueError("Missing swapped event order for the same reference")
        representative[pair] = pair[0]
        mirror[pair] = swapped[0]
    return first, twins, representative, mirror


def _replay(public, sealed):
    first, twins, representative, mirror = _events(np.asarray(public["test"]))
    scores = np.asarray(sealed["scores"])
    original = np.asarray(sealed["route"])
    if (
        scores.shape != (2, 888, 7, 2)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores[:, :, :2]).all()
        or original.shape != (2, 888, 7)
        or original.dtype.kind != "i"
    ):
        raise ValueError("Unexpected R8401 decision table")
    if not np.array_equal(scores[:, :, 0, 1], scores[:, :, 1, 1]):
        raise ValueError("Independent and contextual permission scores differ")
    permit = scores[:, :768, 0, 1] > 0
    use_first = scores[:, :768, :2, 0] >= 0
    selected = np.where(use_first, first[None, :, None], 1 - first[None, :, None])
    result = np.full((2, 888, 3), -1, dtype=np.int8)
    result[:, :768, :2] = np.where(permit[..., None], selected, -1)
    if not np.array_equal(original[..., :2], result[..., :2]):
        raise ValueError(
            "Original routes disagree with the event IDs or permission gate"
        )

    context = scores[:, :768, 1, 0].astype(np.float64)
    choose_first = context[:, representative] >= context[:, mirror]
    candidate = np.where(choose_first, first, 1 - first)
    result[:, :768, 2] = np.where(permit, candidate, -1)
    return result, {
        "representative": representative,
        "mirror": mirror,
        "spread": np.abs(context[:, twins[:, 0]] - context[:, twins[:, 1]]),
    }


def routes(public, sealed):
    """Return independent, contextual and order-swapped routes before any reads."""
    return _replay(public, sealed)[0]


def diagnostics(public, sealed):
    """Representative and reverse row indices, plus absolute twin score gaps.

    The 384 columns of spread are in first-occurrence order of distinct
    three-span prefixes. Both row maps have one entry per structured request.
    """
    return _replay(public, sealed)[1]
