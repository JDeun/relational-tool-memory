"""Audit R9644 observations and identify independent evidence of differing replies."""

import numpy as np
import rtm_repair_memodayscalelog_data as history
from rtm_repair_memodaycausewrite_replay import infer
from rtm_repair_memodayresolve_verify import reconstruct
from rtm_repair_memodaytwincache_audit import audit
from rtm_repair_memodaytwincache_data import generate

eq = np.testing.assert_array_equal


def differing(sites, replies):
    """A pair must name one location and supply opposite signs."""
    if (
        sites.ndim < 1
        or sites.shape[-1] != 8
        or sites.dtype.kind not in "iu"
        or replies.shape != sites.shape
        or not np.isin(sites, np.arange(32)).all()
        or not np.isin(replies, (-1, 1)).all()
    ):
        raise ValueError("Expected eight observed site and sign pairs")
    ordered = np.sort(sites, axis=-1)
    if (ordered[..., 2:] == ordered[..., :-2]).any():
        raise ValueError("A site has at most two copies")
    i, j = np.triu_indices(8, 1)
    repeated = sites[..., i] == sites[..., j]
    disagree = replies[..., i] != replies[..., j]
    flag = (repeated & disagree).any(-1, keepdims=True)
    return np.broadcast_to(flag, (*sites.shape[:-1], 32))


def replay(bank):
    """Rebuild R9644 and check that repair and rollback restore each decision."""
    for key, expected in generate(history.read(9329)["route"], 964401).items():
        eq(bank[key], expected)
    sign = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(sign.sum((1, 3)) >= 32, 1, -1))
    shape = (512, 2, 2, 4, 5)
    rng = np.random.default_rng(945401)
    eq(
        bank["schedule"],
        np.stack([rng.permutation(5) for _ in range(512 * 16)]).reshape(shape),
    )
    for key, size in (("ns", (*shape, 2)), ("build", ()), ("pages", (2,))):
        values = bank[key]
        if values.shape != size or values.dtype.kind not in "iu" or (values <= 0).any():
            raise ValueError("Invalid SQLite timing or storage")
    audit(bank, bank)
    prob, sites, copies, replies = (
        bank[k][..., 4, :] for k in ("prob", "site", "copy", "reply")
    )
    decisions, groups = reconstruct(bank["old"], prob, sites, copies, replies)
    ticks, prior = (decisions[[0, 2]] // 4).astype(np.uint8)
    cause = infer(groups)
    diverse = differing(sites, replies)
    for values in (prob, sites, copies, replies, groups, ticks, cause, prior, diverse):
        eq(values[..., :2, :], values[..., 2:, :])
    return ticks, cause, prior, diverse
