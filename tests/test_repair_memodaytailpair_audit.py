"""Synthetic tamper checks for shared-reader validation. No measurement files."""

import unittest

import numpy as np
import rtm_repair_memodayfocuspair_data as panel
import rtm_repair_memodaytailpair_audit as audit
from rtm_repair_memodaytailpair_policy import decode
from rtm_repair_memodaytailpair_verify import check_gates


def fixtures():
    rng = np.random.default_rng(117)
    index = panel.edges(926701)
    signs = 2.0 * panel.labels(index) - 1.0
    # A single feature identical to the signed target has a scalar ridge solution.
    t = np.linspace(0, 1, 9)[:, None, None]
    y = t * signs[None, ..., 0] + (1 - t) * signs[None, ..., 1]
    scale = np.array([y[:, lang::2].std() for lang in (0, 1)])[:, None]
    head = {}
    for _, name in audit.FIELDS:
        head[name + "_loc"] = np.zeros((2, 1))
        head[name + "_sd"] = scale
        head[name + "_w"] = scale * (128 / 128.1)
        head[name + "_bias"] = np.zeros(2)
    train = {
        k: np.moveaxis(signs, -1, 0)[..., None].astype(np.float32)
        for k, _ in audit.FIELDS
    }
    raw = {k: rng.normal(size=a.shape).astype(np.float32) for k, a in train.items()}
    raw["shifted"] = rng.normal(size=(2, 9, 64, 4, 1)).astype(np.float32)
    raw["shifted"][:, 4] = raw["h"].mean(0)
    order = np.random.default_rng(948701)
    raw.update(
        order=np.stack([order.permutation(27) for _ in range(16)]),
        neutral=np.asarray(0.0),
        unchanged=np.asarray(0.0),
        lengths=np.ones((16, 2), int),
        ns=np.ones((16, 9, 3, 3), int),
        unbound=np.zeros((24, 3)),
        errors=np.zeros((16, 8, 2)),
    )
    return train, index, head, raw


class TailAudit(unittest.TestCase):
    def test_reader_requires_the_right_training_objective(self):
        train, index, head, _ = fixtures()
        error = audit.certify(train, index, head, 1)
        self.assertLess(error.max(), 1e-7)
        head["tail_w"] = -head["tail_w"]
        with self.assertRaises(ValueError):
            audit.certify(train, index, head, 1)

    def test_projection_detects_each_modified_arm(self):
        _, _, head, raw = fixtures()
        score = decode(raw, head)
        self.assertLess(audit.projections(raw, head, score), 1e-9)
        for arm in range(10):
            with self.subTest(arm=arm):
                altered = score.copy()
                altered[arm, 3, 1, 8] += 0.01
                with self.assertRaises(AssertionError):
                    audit.projections(raw, head, altered)

    def test_neutral_means_and_general_logits_must_match(self):
        _, _, _, raw = fixtures()
        self.assertTrue(audit.capture(raw, 1))
        raw["shifted"][1, 4, 2, 0, 0] += 1
        self.assertFalse(audit.capture(raw, 1))
        raw["shifted"][:, 4] = raw["h"].mean(0)
        raw["unbound"][4, 0] = 1e-5
        self.assertFalse(audit.capture(raw, 1))

    def test_resource_claim_requires_every_control(self):
        s = {
            "gain": np.full((2, 3, 2, 10), 8.0),
            "ci": np.ones((2, 3, 2, 10, 2)),
            "restored": np.asarray(True),
            "resource": np.ones((2, 5), bool),
            "effective": np.ones(2, bool),
            "superior": np.ones(2, bool),
            "efficient": np.ones(2, bool),
        }
        check_gates(s)
        s["resource"][1, 4] = False
        with self.assertRaises(AssertionError):
            check_gates(s)
        s["efficient"][1] = False
        check_gates(s)
        s["gain"][0, 0, 1, 3] = -1.01
        with self.assertRaises(AssertionError):
            check_gates(s)
