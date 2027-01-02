"""Replay R9649 SQL queries under independent, mixed and shared replica errors."""

import numpy as np
import rtm_repair_memodayscalelog_data as history
from rtm_repair_memodaycausesafe_audit import differing
from rtm_repair_memodaycausewrite_replay import infer
from rtm_repair_memodayresolve_verify import reconstruct
from rtm_repair_memodaytwincache_audit import audit
from rtm_repair_memodaytwincache_data import generate

eq = np.testing.assert_array_equal
SHAPE = (512, 3, 2, 4, 5)
LOG = ("prob", "site", "copy", "reply")


def _inputs(bank):
    sample = generate(history.read(9329)["route"], 964901)
    original = sample["cache"]
    mask = np.random.default_rng(964902).integers(2, size=(512, 32)).astype(bool)
    # Only the second reply can be replaced. Both twins use the same site mask.
    mixed = original[:, 0].copy()
    np.copyto(mixed[:, :, 1], mixed[:, :, 0], where=mask[:, None, :])
    for key, expected in sample.items():
        if key == "cache":
            expected = np.stack((original[:, 0], mixed, original[:, 1]), axis=1)
        eq(bank[key], expected, strict=True)
    eq(bank["mask"], mask, strict=True)
    sign = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(sign.sum((1, 3)) >= 32, 1, -1))
    rng = np.random.default_rng(964903)
    expected = np.stack([rng.permutation(5) for _ in np.ndindex(SHAPE[:-1])])
    eq(bank["schedule"], expected.reshape(SHAPE))
    for key, size in (("ns", (*SHAPE, 2)), ("build", ()), ("pages", (2,))):
        values = bank[key]
        if values.shape != size or values.dtype.kind not in "iu" or (values <= 0).any():
            raise ValueError("Invalid SQLite timing or storage")
    for key in LOG:
        eq(bank[key].shape, (*SHAPE, 32 if key == "prob" else 8))
        if key != "prob" and bank[key].dtype.kind not in "iu":
            raise ValueError("Expected integer SQL transcripts")


def _pair(bank, regime):
    # The two-regime audit expects a fully shared second arm. It checks the
    # next query before reading its reply and rebuilds all posterior masses.
    pair = [regime, 2]
    raw = {k: bank[k][:, pair] for k in LOG}
    audit(bank | {"cache": bank["cache"][:, pair]}, raw)
    prob, site, copy, reply = (raw[k][..., 4, :] for k in LOG)
    decisions, groups = reconstruct(bank["old"], prob, site, copy, reply)
    ticks, prior = (decisions[[0, 2]] // 4).astype(np.uint8)
    diverse = differing(site, reply)
    eq(diverse[..., 0], (groups == 4).any(-1))
    return ticks, infer(groups), prior, diverse, groups.astype(np.uint8)


def replay(bank):
    """Verify all five policies and return DP choices without using hidden labels."""
    _inputs(bank)
    independent, mixed = _pair(bank, 0), _pair(bank, 1)
    result = []
    for left, right in zip(independent, mixed, strict=True):
        eq(left[:, 1], right[:, 1])
        values = np.concatenate((left[:, :1], right), axis=1)
        eq(values[..., :2, :], values[..., 2:, :])
        result.append(values)
    return tuple(result)
