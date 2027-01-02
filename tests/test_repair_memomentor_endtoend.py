"""Joint checks for all six registrations using generated features only."""

import unittest

import numpy as np
from rtm_repair_memobranchrisk_audit import audit as audit_risk
from rtm_repair_memobranchrisk_check import check as check_risk
from rtm_repair_memobranchrisk_choose import choose
from rtm_repair_memobranchrisk_score import compute as compute_risk
from rtm_repair_memodispute_policy import fingerprint
from rtm_repair_memodispute_verify import select
from rtm_repair_memomentor_policy import decode
from rtm_repair_memoplaceone_policy import validate
from rtm_repair_memoplaceone_score import compare
from rtm_repair_memoplaceone_verify import extra
from rtm_repair_memoruleview_check import check as contrast
from rtm_repair_memoruleview_read import read
from rtm_repair_memoruleview_score import metrics
from rtm_repair_memoselectreport_check import check as verify
from rtm_repair_memoselectreport_policy import branches, gap_at_probe
from rtm_repair_memoselectreport_score import compute
from rtm_repair_memoselectreport_verify import reconstruct
from rtm_repair_memoselectreport_weights import weights
from rtm_repair_memotutor_features import inputs
from rtm_repair_memowritescope_check import check as replay
from rtm_repair_memowritescope_score import compare as scope
from test_repair_memosplit_combined import artificial


def mock():
    d, old = artificial()
    old.update(layer=np.array(1), slot_query=np.ones(2))
    rng = np.random.default_rng(384)
    label = inputs(d, old)["label"]
    x = dict(
        old,
        trainLabel=label,
        priorHash=fingerprint(old, "slot"),
        trace=np.zeros((2, 128, 5)),
        initial=old["initial"][:2],
        trainSeconds=np.ones(2),
    )
    x["paths"] = np.char.replace(old["paths"], "noHistoryFit", "prior")
    x["scores"] = np.zeros((1024, 2, 8, 8), dtype=np.float32)
    h = decode(d, x, old)
    y = dict(
        x,
        paths=np.delete(x["paths"], [1, 7, 15]),
        timing=x["timing"][:13],
        priorHash=fingerprint(x, "slot"),
        scores=x["scores"].copy(),
        logits=x["logits"].copy(),
    )
    y["logits"][:, :, 1] = x["logits"][:, :, 0]
    for name in ("slot", "external"):
        y[name + "_query.weight"] = np.zeros((8, 11))
    for k, n in (("train", 1024), ("test", 1024), ("general", 120)):
        y[k + "Query"] = rng.normal(size=(n, 11))
    row = validate(d, y, x)
    assert h["scores"].shape == (128, 2, 8, 8, 8)
    a = {k: np.stack([v, v]) for k, v in row.items()}
    a["scores"] = rng.normal(size=a["scores"].shape)
    a["scores"][:, :, 1, :, 7] = a["scores"][:, :, 0, :, 7]
    a["direct"] = read(a["scores"], a["states"])
    target = (a["states"][0] >= 4).astype(int)
    keep, reply, actions = select(a, target)
    return d, x, y, a, target, keep, reply, actions


class Pipeline(unittest.TestCase):
    def test_prewrite_query_and_prior_integrity(self):
        d, x, y, *_ = mock()
        y["slot_query.weight"][0] = 1
        with self.assertRaises(AssertionError):
            validate(d, y, x)
        y["slot_query.weight"][:] = 0
        y["logits"][0, 0, 1, 0] += 1
        with self.assertRaises(AssertionError):
            validate(d, y, x)

    def test_action_and_query(self):
        d, _, _, h, t, keep, r, a = mock()
        g = d["trainGroup"]
        direct = h["direct"][np.arange(2)[:, None], np.arange(128), r] > 0
        joined = np.concatenate((direct, a[..., :33]), axis=3)
        contrast(joined, t, keep, g, metrics(joined, t, keep, g))
        z = compare(h, r, t, keep, g)
        np.testing.assert_equal(z["evidence"], z["improved"] & z["repair"])
        np.testing.assert_equal(
            z["placementImproved"],
            (z["counts"][:, 0] - z["counts"][:, 1] >= 8) & (z["interval"][:, 3, 0] > 0),
        )
        for k, v in extra(a, direct, t, keep, g).items():
            np.testing.assert_allclose(z[k], v, atol=1e-12, rtol=0)

    def test_gate_and_corruption(self):
        d, x, _, h, t, keep, r, a = mock()
        g = d["trainGroup"]
        gap = gap_at_probe(h["scores"], h["states"], h["choice"])
        np.testing.assert_equal(gap, reconstruct(h))
        q = weights(gap)
        table = np.stack([branches(d, x, row) for row in h["actions"]])
        args = q, table, r, t, keep, g
        ref = compute(*args)
        verify(*args, ref)
        observations = h["scores"], h["states"], h["choice"], table
        routes = choose(*observations)
        audit_risk(*observations, routes)
        panel = routes, table, r, t, keep, g, q
        result = compute_risk(*panel)
        check_risk(*panel, result)
        np.testing.assert_allclose(result["rate"][..., 27:33], ref["rate"][..., 0])
        np.testing.assert_allclose(
            result["rate"][..., 33:], ref["rate"][..., 2:].reshape(2, 2, -1)
        )
        allow = (np.arange(2288).reshape(2, 1144) % 3) != 1
        raw = a[..., [0, 8]]
        active = np.where(allow[:, :1024].reshape(2, 128, 8), raw[..., 0], raw[..., 1])
        paths = np.concatenate((active[..., None], raw), axis=-1)
        z = scope(allow, h["top"], h["kl"], paths, t, keep, g)
        replay(allow, h["top"], h["kl"], raw, t, keep, g, z)
