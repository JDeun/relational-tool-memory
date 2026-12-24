"""Synthetic ranked DP reads, with no stored runs."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayprobepriority_audit as verify
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaytwincache_measure import probe


def fixture():
    bank = generate(np.arange(64, dtype=np.int32).reshape(32, 2), 961301, count=2)
    priority = np.stack([np.arange(16) % 3, -np.arange(16)])
    shape = (2, 2, 2, 4, 3)
    rng = np.random.default_rng(961302)
    bank.update(
        schedule=np.stack([rng.permutation(3) for _ in range(32)])
        .reshape(shape)
        .astype(np.int8),
        build=np.asarray(10),
        pages=np.array([2, 4096]),
        ns=np.ones((*shape, 2), np.int64),
        prob=np.empty((*shape, 32)),
    )
    for key in ("site", "copy", "reply"):
        bank[key] = np.empty((*shape, 8), np.int8)
    for idx in np.ndindex(shape):
        h, shared, twin, phase, arm = idx
        order = bank["order"][h]
        if arm:
            order = order[np.argsort(-priority[arm - 1, order % 16], kind="stable")]
        answers = (
            bank["cache"][h, shared, twin]
            if phase % 2
            else np.tile(bank["truth"][h, twin], (2, 1))
        )
        log, p = probe(lambda r, s, a=answers: a[r, s], bank["old"][h], order, "dp")
        bank["site"][idx], bank["copy"][idx], bank["reply"][idx] = zip(
            *log, strict=True
        )
        bank["prob"][idx] = p
    return bank, priority


class PriorityAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.priority = fixture()

    def test_transcripts(self):
        self.assertIsNone(verify._replay(self.bank, self.priority))
        with self.assertRaises(AssertionError):
            verify._replay(self.bank, self.priority[::-1])

    def test_bad_priority(self):
        for value in (np.zeros((2, 17)), np.full((2, 16), np.nan)):
            with self.assertRaises(ValueError):
                verify._replay(self.bank, value)

    def test_corruption(self):
        for key in (
            "schedule",
            "pages",
            "build",
            "ns",
            "site",
            "copy",
            "reply",
            "prob",
        ):
            arr = self.bank[key].copy()
            if key in ("site", "copy", "reply", "prob"):
                arr[0, 0, 0, ::2, 0, 0] += 1
            elif key == "schedule":
                arr.flat[0] = 9
            else:
                arr.flat[0] = 0
            with self.subTest(key=key), self.assertRaises((ValueError, AssertionError)):
                verify._replay(self.bank | {key: arr}, self.priority)

    def test_modified_history(self):
        route = self.bank["route"]
        with (
            patch.object(verify.history, "read", return_value={"route": route}),
            self.assertRaises(AssertionError),
        ):
            verify.audit(self.bank | {"route": route + 1}, self.priority)
