"""R7950. Replay late writes and each omitted slot against fixed R7933 controls."""

import numpy as np
import rtm_repair_memoparallel_verify as replay
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memoprecise_verify import _close
from rtm_repair_memorevise_verify import _paired, _vote
from rtm_repair_memoreviseorder_verify import _RATES

_PRIOR = (0, 1, 5, 6)
_LAYOUT = (2, 3, 64, 2, 2, 2)


def decisions(d, raw, prior, z):
    if len(raw) != 2:
        raise ValueError("Expected both backbones")
    np.testing.assert_array_equal(d["profiles"], replay._PROFILES)
    # This reconstructs the four rotations and their answer masses, the
    # observation keys and both correction paths, then solves the ridge by QR.
    coef, ridge = replay._ridge(d)
    _close(prior["coef"], coef, "coef")
    np.testing.assert_array_equal(z["coef"], prior["coef"], err_msg="frozen coef")
    previous = _values(prior["margins"], (*_LAYOUT, 9))
    mix = replay._mix()
    common = {"rates": np.array(_RATES) / 20, "mix": mix}
    expected = {**common, "vote": _vote(previous)}
    _check({k: prior[k] for k in expected}, expected)
    _close(previous[..., 8], np.stack((ridge, ridge)), "prior ridge")

    margins = np.empty((*_LAYOUT, 17))
    for m, trace in enumerate(raw):
        norms = _values(trace["channelNorm"], (3, 1024, 3))
        # Four tanh coordinates scaled by factors between 0.75 and 1.25.
        # These lengths are not probabilities and need not sum to one.
        if norms.min() < 0 or norms.max() > 2.5 + 1e-6:
            raise ValueError("Invalid channelNorm")
        margins[m, ..., :8] = replay._trace(trace)
        dropped = _values(trace["dropLogits"], (3, 64, 2, 2, 2, 2, 3, 2))
        margins[m, ..., 14:] = _paired(dropped)
    margins[..., 8] = ridge
    margins[..., 9] = margins[:, 1:2, ..., 0]
    margins[..., 10:14] = previous[..., _PRIOR]
    _close(z["margins"], margins, "margins")
    vote = _vote(margins)
    np.testing.assert_array_equal(
        vote[..., 7], prior["vote"][..., 7], err_msg="disabled"
    )
    expected = {**common, "vote": vote}
    _check({k: z[k] for k in expected}, expected)
    return vote, mix


def _scores(vote, mix):
    # Marginalizing both equally likely truths cancels the cross term e*f.
    # The two remaining contrasts use the diagonal and off-diagonal votes.
    counts = vote.reshape(2, 3, 16, 8, 2, 2, 17).sum(3)
    diagonal = counts[..., 0, 0, :] - counts[..., 1, 1, :]
    opposite = counts[..., 0, 1, :] - counts[..., 1, 0, :]
    groups = np.empty((2, 16, 5, 17))
    for r, (e, f) in enumerate(_RATES):
        numerator = (20 - e - f) * diagonal + (f - e) * opposite
        # Eight observations per field, two truths, and +/- half a point
        # around 0.5 for a signed vote. Rates are in twentieths.
        groups[:, :, r] = 0.5 + np.einsum("mpfk,p->mfk", numerator, mix[r]) / 640
    return {"groups": groups, "summary": groups.mean((1, 2))}


def verify(d, raw, prior, z, y):
    vote, mix = decisions(d, raw, prior, z)
    result = {**_scores(vote, mix), **replay._general(raw)}
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memopersist_data as old
    import rtm_repair_memoseparate_data as src

    sources = (7933, 7945, 7946, 7947, 7948, 7949)
    paths = (
        old.file(7933, "policy"),
        src.DEST,
        src.file(7946, "qwen"),
        src.file(7947, "gemma"),
        src.file(7948, "policy"),
        src.file(7949, "score"),
    )
    prior, d, q, g, z, y = (
        src.io.load(path, src.PINS[n]) for path, n in zip(paths, sources, strict=True)
    )
    result = verify(d, (q, g), prior, z, y)
    meta = {
        "run": 7950,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in sources],
        "layout": "Check rotating training masses, signed keys, QR ridge, paired live and repaired votes, prior readers and omitted slots. Recompute all 17 readers from diagonal and off-diagonal vote contrasts and verify general controls.",
    }
    if save:
        src.io.save(src.file(7950, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
