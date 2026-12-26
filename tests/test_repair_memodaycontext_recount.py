"""Shuffled human-readable prompts and hand-constructed synthetic catalogues."""

import unittest

import numpy as np
from rtm_repair_memodaycontext_recount import check
from rtm_repair_memodaycontext_text import bank


def _fixture():
    shuffle = np.random.default_rng(735).permutation(256)
    public = {
        "trainPrompts": np.array(bank("train")),
        "prompts": np.array(bank("test"))[shuffle],
    }
    episodes = {}
    rows = np.arange(32)
    for split, offset in (("train", 1), ("test", 3)):
        provider = np.arange(4)
        offers = np.empty((32, 4, 8), dtype=int)
        offers[:, :, 0] = provider // 2
        offers[:, :, 1] = 2 + provider % 2
        offers[:, :, 2:] = provider[:, None]
        offers = (offers + rows[:, None, None] + offset) % 8
        sku = 4 + rows % 4
        old = (rows // 4) % 4
        actual = rows % 4
        other = actual ^ (1 + (rows // 4) % 2)
        archive = offers[rows, old].copy()
        archived = (rows + offset + 7) % 8
        archive[rows, sku] = archived
        episodes[split + "_offers"] = offers
        episodes[split + "_archive"] = archive
        episodes[split + "_sku"] = sku
        episodes[split + "_observed"] = offers[rows, actual, :2]
        episodes[split + "_changed"] = offers[rows, other, :2]
        episodes[split] = np.column_stack((archived, (actual + rows + offset) % 8))
        if split == "test":
            episodes["wrong"] = np.column_stack((archived, (other + rows + offset) % 8))
            episodes["restored"] = episodes["test"].copy()

    def labels(split, ids):
        return np.stack(
            [episodes[split][:, int((i % 2) != ((i // 2) % 2))] for i in ids]
        )

    episodes["trainY"] = labels("train", range(128))
    answers = labels("test", shuffle)
    prediction = np.broadcast_to(answers, (2, 3, 13, 256, 32)).astype(np.int8)
    return public, episodes, prediction, shuffle


class ContextRecountTest(unittest.TestCase):
    def test_metric_order_pairing_and_seed_average(self):
        p, d, pred, perm = _fixture()
        # A personal-only answer gets half of the individual responses and
        # no full pair. Missing all second-city responses gets half of both.
        pred[:, :, 1] = d["test"][:, 0]
        pred[:, :, 2, perm % 2 == 1] = (pred[:, :, 2, perm % 2 == 1] + 1) % 8
        pred[1, 0, 3] = (pred[1, 0, 3] + 1) % 8
        pred[0, 1, 4, 0, 0] = (pred[0, 1, 4, 0, 0] + 1) % 8
        expected = np.ones((2, 2, 13))
        expected[0, :, 1] = 0.5
        expected[1, :, 1] = 0
        expected[:, :, 2] = 0.5
        expected[:, 1, 3] = 2 / 3
        expected[:, 0, 4] -= 1 / np.array([3 * 8192, 3 * 4096])
        got = check(p, d, pred)
        np.testing.assert_allclose(got, expected, atol=1e-15, rtol=0)
        reversed_public = {**p, "prompts": p["prompts"][::-1]}
        np.testing.assert_array_equal(
            got, check(reversed_public, d, pred[:, :, :, ::-1])
        )

    def test_prompt_and_label_corruption(self):
        p, d, pred, _ = _fixture()
        for key in ("prompts", "trainPrompts"):
            bad = p[key].copy()
            bad[0] = bad[1]
            with self.assertRaises(AssertionError):
                check({**p, key: bad}, d, pred)
        with self.assertRaises(AssertionError):
            check({**p, "trainPrompts": p["trainPrompts"][::-1]}, d, pred)
        for k in ("trainY", "train", "test", "wrong", "restored"):
            bad = d[k].copy()
            bad[0, 1] ^= 1
            with self.subTest(key=k), self.assertRaises(AssertionError):
                check(p, {**d, k: bad}, pred)

    def test_supplier_and_corruption_checks(self):
        p, d, pred, _ = _fixture()
        for split in ("train", "test"):
            changed = d[split + "_changed"].copy()
            changed[0] = d[split + "_observed"][0]
            archive = d[split + "_archive"].copy()
            archive[0, 2] ^= 1
            offers = d[split + "_offers"].copy()
            offers[0, 3, :2] = offers[0, 2, :2]
            for field, altered in (
                ("offers", offers),
                ("archive", archive),
                ("changed", changed),
            ):
                with (
                    self.subTest(split=split, field=field),
                    self.assertRaises(AssertionError),
                ):
                    check(p, {**d, split + "_" + field: altered}, pred)
        with self.assertRaises(ValueError):
            check(p, d, pred[0])
        pred[0, 0, 0, 0, 0] = 8
        with self.assertRaises(ValueError):
            check(p, d, pred)
