"""R8350. Audit the three signed rule choices before seeing any live answers."""

import numpy as np
from rtm_repair_memotwin_bound import audit

_RULES = np.unpackbits(
    np.array([15, 240, 51, 204, 85, 170, 102, 153], np.uint8)[:, None],
    axis=1,
    bitorder="little",
)


def _validate(episode, scores, slot, logits, base, soft, repeat):
    if episode.shape != (256, 8) or episode.dtype.kind not in "iu":
        raise ValueError("Expected 256 integer history tables")
    if slot.shape != (256, 2, 3) or slot.dtype.kind not in "iu":
        raise ValueError("Expected three integer rule IDs per reply")
    if not np.isin(slot, np.arange(8)).all():
        raise ValueError("Invalid signed rule ID")
    for data, shape, dtype in (
        (scores, (256, 3, 8), np.float64),
        (logits, (256, 2, 3, 8, 2), np.float32),
        (base, (256, 8, 2), np.float32),
        (soft, (256, 2, 8, 2), np.float32),
        (repeat, (256, 8, 2), np.float32),
    ):
        if data.shape != shape or data.dtype != dtype or not np.isfinite(data).all():
            raise ValueError(f"Expected finite {dtype.__name__} values shaped {shape}")


def _rank(mask, hybrid):
    """Return the more and less supported rules, preferring the lower ID on ties."""
    np.testing.assert_array_equal(mask.sum(axis=-1), 2)
    # nonzero enumerates the candidates in ascending order within each pair.
    lo, hi = np.nonzero(mask)[2].reshape(256, 2, 2).transpose(2, 0, 1)
    i = np.arange(256)[:, None]
    higher = hybrid[i, hi] > hybrid[i, lo]
    return np.where(higher, hi, lo), np.where(higher, lo, hi)


def verify(episode, scores, slot, logits, base, soft, repeat):
    """Verify all potential first replies and return the two-question decision tree."""
    inputs = tuple(map(np.asarray, (episode, scores, slot, logits, base, soft, repeat)))
    _validate(*inputs)
    episode, scores, slot, logits, _, _, repeat = inputs
    np.testing.assert_array_equal(repeat, logits[:, 0, 0], err_msg="Write not restored")
    bound = audit(episode)
    support, choice, follow = (bound[k] for k in ("support", "choice", "follow"))
    matches = _RULES.T[choice, None, :] == np.arange(2)[None, :, None]
    one = matches & support[:, None, :]
    best, second = _rank(one, scores[:, 0])
    outside, _ = _rank(matches & ~support[:, None, :], scores[:, 0])
    expected = np.stack((best, second, outside), axis=-1)
    np.testing.assert_array_equal(slot, expected, err_msg="Invalid signed rule plan")

    # The next observed bit indexes a rule, regardless of the hybrid ranking.
    best_reply = _RULES[best, follow]
    second_reply = _RULES[second, follow]
    np.testing.assert_array_equal(best_reply + second_reply, 1)
    resolved = np.where(
        best_reply[..., None] == np.arange(2), best[..., None], second[..., None]
    )
    return {
        "choice": choice,
        "follow": follow,
        "support": support,
        "one": one,
        "resolved": resolved,
    }
