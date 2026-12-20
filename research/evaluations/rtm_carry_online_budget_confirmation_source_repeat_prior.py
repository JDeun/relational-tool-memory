"""R5653. Infer class prevalence and two rates from repeated checks per history."""

from functools import lru_cache
from itertools import product
from math import comb
from numbers import Integral

import numpy as np

FIELDS = ("prevalence", "low", "high")
LENGTHS = (64, 256)
BUDGET = 32768
PREVALENCES = np.arange(2, 39) / 40
OFFSETS = np.arange(-8, 9) / 200
WIDTHS = (0.75, 1.0, 1.25)
BATCH = 128


def sample(prevalence, actual, j, a, b, r, length):
    """Draw a histogram from a mixture of binomials, one class per history."""
    actual = np.asarray(actual, dtype=float)
    if (
        any(
            not isinstance(v, Integral) or isinstance(v, bool)
            for v in (j, a, b, r, length)
        )
        or j not in range(3)
        or a not in range(4)
        or b not in range(4)
        or r not in range(64)
        or length not in LENGTHS
        or not np.isscalar(prevalence)
        or not 0 <= prevalence <= 1
        or actual.shape != (2,)
        or not ((0 <= actual) & (actual <= 1)).all()
    ):
        raise ValueError("Invalid R5653 generating probabilities or draw index")
    k = np.arange(length + 1)
    coefficient = np.array([comb(length, i) for i in k], float)
    q = actual[:, None]
    pmf = coefficient * q**k * (1 - q) ** (length - k)
    mixture = (1 - prevalence) * pmf[0] + prevalence * pmf[1]
    if not abs(mixture.sum() - 1) < 1e-12:
        raise ArithmeticError("Invalid repeated-check distribution")
    rng = np.random.default_rng(np.random.SeedSequence([5653, j, a, b, r, length]))
    return rng.multinomial(BUDGET // length, mixture).astype(np.int64, copy=False)


@lru_cache(maxsize=4)
def _basis(length, low, high):
    """Uniform independent grid. Do not truncate or clip boundary hypotheses."""
    prevalence, offset, width = np.array(list(product(PREVALENCES, OFFSETS, WIDTHS))).T
    midpoint = (low + high) / 2 + offset
    half_gap = (high - low) * width / 2
    params = np.column_stack((prevalence, midpoint - half_gap, midpoint + half_gap))
    if not (
        (params[:, 1] > 0) & (params[:, 1] < params[:, 2]) & (params[:, 2] < 1)
    ).all():
        raise ValueError("Fitted rates must support the full ordered prior grid")
    k = np.arange(length + 1)
    log_comb = np.log(np.array([comb(length, i) for i in k], float))

    def log_pmf(rate):
        return log_comb + k * np.log(rate) + (length - k) * np.log1p(-rate)

    log_mix = np.logaddexp(
        np.log1p(-params[:, :1]) + log_pmf(params[:, 1:2]),
        np.log(params[:, :1]) + log_pmf(params[:, 2:3]),
    )
    if not np.isfinite(log_mix).all():
        raise ArithmeticError("Nonfinite mixture likelihood")
    params.setflags(write=False)
    log_mix.setflags(write=False)
    return params, log_mix


def estimate(hist, fitted):
    """Return posterior means with axes [*histogram batches, prevalence/low/high]."""
    hist = np.asarray(hist)
    fitted = np.asarray(fitted, float)
    if (
        hist.ndim < 1
        or hist.shape[-1] - 1 not in LENGTHS
        or hist.dtype.kind not in "iu"
        or not (hist >= 0).all()
        or not (hist > 0).any(-1).all()
        or fitted.shape != (2,)
        or not (0 < fitted[0] < fitted[1] < 1)
    ):
        raise ValueError("Expected nonempty frequency histograms and ordered rates")
    params, log_mix = _basis(hist.shape[-1] - 1, *fitted)
    counts = hist.reshape(-1, hist.shape[-1])
    result = np.empty((len(counts), len(FIELDS)))
    for start in range(0, len(counts), BATCH):
        block = slice(start, start + BATCH)
        log_weight = counts[block].astype(float) @ log_mix.T
        log_weight -= log_weight.max(axis=1, keepdims=True)
        with np.errstate(under="ignore"):
            np.exp(log_weight, out=log_weight)
        result[block] = (log_weight @ params) / log_weight.sum(1, keepdims=True)
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite posterior estimate")
    return result.reshape(*hist.shape[:-1], len(FIELDS))
