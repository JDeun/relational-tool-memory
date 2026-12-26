"""Exercise the branch indexing and the independent verifier on a shuffled grid."""

import unittest

import numpy as np
from rtm_repair_memoreadfirst_check import check
from rtm_repair_memoreadfirst_score import reveal, stats
from rtm_repair_memoreadfirst_text import NOVEL
from rtm_repair_memoreadfirst_verify import rebuild
from rtm_repair_memowritepool_score import one
from rtm_repair_memowritepool_verify import reconstruct


def mock():
    rand = np.random.default_rng(8313)
    idx, ordr, mode = np.unravel_index(rand.permutation(512), (128, 2, 2))
    template = idx % 64 % 12
    text = np.array(NOVEL)[idx // 64, template, ordr, mode]
    v = {
        "testText": text,
        "testIndex": idx,
        "mate": np.argsort(idx * 4 + 2 * ordr + mode)[idx * 4 + 2 * ordr + 1 - mode],
    }
    ix, family, lang = reveal(v)
    allow = mode == 1
    allow[7:13] = ~allow[7:13]
    access = np.where(allow, idx, -1)
    top = np.zeros((128, 2, 2), int)
    kl = np.zeros((128, 2), float)
    z = {
        k: np.asarray([v])
        for k, v in stats(allow[ix], access[ix], top, kl, lang).items()
    }
    z.update(ix=ix, template=family, language=lang, top=top[None], kl=kl[None])
    g = {"allow": allow[None]}
    keep = rand.random((1, 128, 8)).argsort(2) != 0
    pos = np.where(keep[0])[1].reshape(128, 7)[:, 1]
    truth = {
        "keep": keep,
        "target": rand.integers(2, size=(128, 8)),
        "reply": rand.integers(2, size=(1, 128)),
    }
    x = {
        "row": pos[idx],
        "logits": rand.normal(size=(512, 2, 5, 2)),
        "base": rand.normal(size=(512, 2)),
        "access": access[:, None, None],
    }
    earlier = {"actions": rand.random((1, 128, 2, 8, 21)) > 0.5}
    output = x["logits"].argmax(-1).astype(bool)
    a = {
        "position": pos[None],
        "direct": earlier["actions"][0, np.arange(128), :, pos, 10:21][None],
        "actions": np.stack(
            [
                output[:, :, 3],
                output[:, :, 0],
                output[:, :, 4],
                np.tile(x["base"].argmax(1).astype(bool)[:, None], (1, 2)),
            ],
            -1,
        )[None],
    }
    return v, g, z, truth, x, earlier, a


class ReplayTest(unittest.TestCase):
    def test_end_to_end(self):
        v, g, z, truth, x, earlier, a = mock()
        base = {"language": np.arange(256) % 128 // 64}
        ix, _ = rebuild(v, base, z)
        score = one(a, g, z, truth, 0)
        arrays = reconstruct(x, earlier, a, truth, 0, ix)
        check(*arrays, z["top"][0], z["kl"][0], z["template"], score)
        self.assertFalse(score["noRead"])

    def test_unused_branch(self):
        _, _, z, truth, x, earlier, a = mock()
        a["direct"][0, 0, 1 - truth["reply"][0, 0], 10] ^= True
        with self.assertRaises(AssertionError):
            reconstruct(x, earlier, a, truth, 0, z["ix"])

    def test_bad_order(self):
        v, _, z, *_ = mock()
        v["testText"][z["ix"][0, 1, 1]] = v["testText"][z["ix"][0, 0, 1]]
        with self.assertRaises(ValueError):
            rebuild(v, {"language": np.arange(256) % 128 // 64}, z)
