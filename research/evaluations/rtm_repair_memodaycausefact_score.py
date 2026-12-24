"""R9637. Separate explanation choice from changing the source itself."""

import numpy as np
import rtm_repair_memodaycausefact_policy as m
import rtm_repair_memodaycausesplit_data as split
from rtm_repair_memodaytwinnative_score import contrasts


def count(scores, positions, groups, truth, labels):
    n = len(truth)
    if (
        positions.shape != (4, n, 2, 2, 4, 32)
        or groups.shape != positions.shape[1:]
        or not np.isin(groups, range(6)).all()
        or not np.isin(positions, range(9)).all()
        or not np.isin(truth, (-1, 1)).all()
    ):
        raise ValueError("Invalid site decisions")
    np.testing.assert_array_equal(positions[..., :2, :], positions[..., 2:, :])
    pos = positions[..., 1, :]
    site = np.arange(32) % 16
    side = (truth[..., None, :] < 0).astype(int).swapaxes(1, 2)
    choice = pos[0] // 3
    np.testing.assert_array_equal(
        choice, np.broadcast_to(choice[..., :1], choice.shape)
    )
    confusion = (choice[..., 0, None] == np.arange(3)).sum(0)
    local = groups[..., 1, :]
    mask = local[..., None] == np.arange(6)
    visits = mask.sum((0, 2, 3))
    changed = (mask & (pos[0] != pos[1])[..., None]).sum((0, 2, 3))
    # Store sufficient counts for A versus B by local evidence. A and B differ
    # only in their source index. Compile once for all twelve reader grids.
    freq = np.zeros((2, 6, 9, 3, 16, 2), np.int64)
    for k in range(2):
        np.add.at(
            freq[k], (local[:, k], pos[0, :, k], pos[1, :, k] % 3, site, side[:, 0]), 1
        )
    context = np.empty((2, 2, 2, 3, 4, n, 16))
    switch = np.empty((2, 2, 2, 3, 6, 2), np.int64)
    for a, i, j in np.ndindex(2, 2, 3):
        grid = scores[a, i, m.READERS[j]].reshape(9, 16, 16)
        right = (grid[..., None] > 0) == labels
        valid = right.sum(-2, dtype=np.int8)[pos, site, side]
        row = valid.reshape(4, n, 2, 2, 2, 16).sum(-2).mean(-2).transpose(2, 0, 1, 3)
        context[a, i, :, j] = row
        prior = right.reshape(3, 3, 16, 16, 2)[np.arange(9) // 3]
        current = right[:, None]
        diff = np.stack((current & ~prior, prior & ~current), -1).sum(-3)
        switch[a, i, :, j] = np.einsum("rgapct,apctd->rgd", freq, diff)
    return {
        "context": context,
        "visits": visits,
        "changed": changed,
        "confusion": confusion,
        "switch": switch,
    }


def effects(context):
    a, b, c, d = np.moveaxis(context, -3, 0)
    differences = np.stack((a - d, a - b, a - c, c - d, b - d, a - b - c + d), -3)
    # The resampler returns path zero minus each later path.
    reference = np.concatenate(
        (np.zeros_like(differences[..., :1, :, :]), -differences), -3
    )
    gain, ci = contrasts(reference)
    return gain[..., 1:], ci[..., 1:, :]


def report():
    policy = m.read(9636)
    labels = m.original.focus.labels(m.original.read(9617)["index"]).reshape(16, 16, 2)
    scores = np.stack([m.original.read(9624)["scores"], split.read(9631)["scores"]])
    out = count(
        scores,
        policy["positions"],
        policy["groups"],
        m.original.read(9618)["truth"],
        labels,
    )
    out["effect"], out["ci"] = effects(out["context"])
    out["mean"] = out["context"].sum(-1).mean(-1)
    return {
        "run": 9637,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9617, 9618, 9624, 9631, 9636)],
        "seed": 946101,
        "readers": m.READERS,
        "effects": m.EFFECTS,
        "layout": "Full/split, model, independent/shared, reader, cell or effect. A−B source changes by local group, gains/losses over 1024 worlds. Confusion by regime, true twin and inferred bank once per history. No extra queries.",
    }, out


if __name__ == "__main__":
    m.io.save(m.file(9637, "score"), *report())
