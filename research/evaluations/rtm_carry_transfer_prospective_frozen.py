"""R2075. Verify fixed calibration weights and freeze target-free predictions."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_transfer_prospective_large as large
import rtm_carry_transfer_twins as twins
import torch

study = large.study
model = twins.model
sha = study.small.sha
PATH = large.PATH.with_name("rtm-autoresearch-2075-transfer-frozen.npz")
REG = "ca46adedc4dba289979f5c7ca77a78570ade552d8cb3365b84816bb19c3b21f5"


def prepare(large_lock, small_lock):
    assert sha(large.PATH) == large_lock and sha(study.FROZEN) == small_lock
    assert sha(model.PATH) == REG
    origin = sha(study.PATH)
    with np.load(model.PATH, allow_pickle=False) as prior:
        weights = prior["weights"]
        np.testing.assert_array_equal(prior["names"], model.NAMES)
    with (
        large.active(origin),
        patch.object(model, "PREVIOUS", small_lock),
        patch.object(model, "learned", return_value=weights),
    ):
        p = model.prepare(large_lock)
        doc = study.small.read(study.PATH)
        assert str(doc["source"]) == sha(study.panel.PATH)
        assert str(study.small.read(study.FROZEN)["source"]) == origin
        pairs, total = twins.pairs(doc["paths"], doc["steps"], doc["slot"])
        p.update(
            pairs=pairs,
            eligible=np.array(total),
            features=np.array(origin),
            calibration=np.array(REG),
        )
        check_pairs(p, doc)
        return p


def check_pairs(p, doc):
    split, _, _ = model.groups(doc)
    a = p["pairs"]
    h, t, word, j, i, k, slot, first = a.T
    assert len(np.unique(a[:, :3], axis=0)) == len(a)
    masks = doc["paths"]
    np.testing.assert_array_equal(masks[h, i] % (2 << j), word)
    np.testing.assert_array_equal(masks[h, k] % (2 << j), word + (1 << j))
    for z in (i, k):
        assert split["new"][h, z, t].all() and split["first"][h, z, first].all()
        np.testing.assert_array_equal(doc["slot"][h, z, t], slot)
    np.testing.assert_allclose(
        doc["x"][h, i, first], doc["x"][h, k, first], atol=1e-10, rtol=0
    )
    w = masks[h, i] ^ doc["original"][h]
    u = masks[h, k] ^ doc["original"][h]
    decisions = doc["decisions"]
    np.testing.assert_array_equal(decisions[h, :, w], decisions[h, :, u])
    rank = decisions[h, 0, w]
    assert (doc["steps"][h, rank] <= first).all() and (rank < j).all()
    assert (decisions[h, 1, w] != slot - 1).all()
    for r in p["forecast"]:
        np.testing.assert_allclose(
            r[:, h, i, first], r[:, h, k, first], atol=1e-10, rtol=0
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = prepare(*sys.argv[1:])
    study.features.fresh.save(PATH, p)
    for j in range(2):
        h = p["pairs"][:, 0]
        s = h[h // 128 == j]
        print(j, len(s), len(np.unique(s)))
