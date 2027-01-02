"""Synthetic bilingual routing replay without a dependency on policy archives."""

import unittest

import numpy as np
from rtm_repair_memoauditwhich_replay import replay as history
from rtm_repair_memodispute_checkdirect import checkdirect
from rtm_repair_memodispute_replay import replay as evidence
from rtm_repair_memofollow_verify import direct_scores
from rtm_repair_memopairroute_verify import _verify_model, check
from rtm_repair_memostaleone_replay import replay as inverted


def _capture():
    rng = np.random.default_rng(119)
    state = np.stack([rng.permutation(8) for _ in range(256)])
    q, m, p = state // 4, state // 2 % 2, state % 2
    a, c = rng.integers(2, size=(2, 256, 8))
    bits = np.stack((a, a ^ m, c, c ^ p, q), axis=-1)
    labels = np.stack((q, m, p, m == p), axis=1)
    ids = np.arange(128)
    train = labels[ids, ids % 4] ^ (ids[:, None] % 8 >= 4)
    d = {"bits": bits, "train": train}
    emb = rng.normal(size=(256, 23))
    emb[1] = emb[0]
    emb[128:] = emb[np.resize([0, 2, 7], 128)]
    prior = evidence(emb, bits, train)
    choice = prior["choice"]
    past = history(emb, bits, train, choice)
    changed = inverted(emb, bits, train, choice)
    clean = checkdirect(
        emb,
        bits,
        train,
        choice,
        prior["coeff"],
        direct_scores(d, emb, np.zeros((256, 4)))[..., 1:],
    )
    logits = rng.normal(size=(1024, 2, 15, 2)).astype(np.float32)
    for k in (8, 13, 14):
        logits[:, 1, k] = logits[:, 0, k]
    x = {
        "emb": emb,
        "choice": np.tile(choice, 2),
        "staleIndex": changed["index"],
        "logits": logits,
    }
    decisions = logits.reshape(128, 8, 2, 15, 2).swapaxes(1, 2).argmax(-1).astype(bool)
    prior_actions = np.empty((2, 1, 128, 8, 26), bool)
    current = np.empty((2, 1, 128, 2, 8, 26), bool)
    for j, direct in enumerate((clean, changed["direct"])):
        prior_actions[j, 0, ..., 0] = decisions[:, 0, :, 13 + j]
        prior_actions[j, 0, ..., 1] = decisions[:, 0, :, 8]
        prior_actions[j, 0, ..., 2:] = past["past"][j]
        current[j, 0, ..., 0] = decisions[..., 11 + j]
        current[j, 0, ..., 1] = decisions[..., 8]
        current[j, 0, ..., 2:] = direct > 0
    target = rng.integers(2, size=(128, 8))
    mask = state[128:] == choice[:, None]
    base = {"target": target, "repKeep": ~mask[None], "repReply": target[mask][None]}
    audit = past["gap"] >= 1
    h = {
        "index": past["index"][None],
        "choice": choice[None],
        "gap": past["gap"][None],
        "audit": audit[None],
        "stored": past["stored"][:, None],
        "past": prior_actions,
        "current": current,
    }
    z = {"observed": past["stored"][:1], "audited": audit.sum(keepdims=True)}
    return d, x, h, base, z


def _cases():
    rng = np.random.default_rng(94)
    group, kind = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    keep = rng.integers(8, size=(2, 128, 1)) != np.arange(8)
    wins = np.zeros((2, 2, 128, 3, 26), bool)
    wins[:, 0, :, 0, 0] = kind < 6
    wins[:, 1, :, 0, 0] = kind < np.where(group < 8, 5, 7)
    wins[0, :, :, 1, 0] = wins[1, :, :, 2, 0] = kind < 7
    wins[1, :, :, 1, 0] = wins[0, :, :, 2, 0] = kind < 3
    wins[..., 1] = True
    wins[..., 0, 2] = (group % 2 == 0) & (kind < 6)
    wins[..., 2, 25] = (group % 2 == 1) & (kind < 6)
    actions = np.where(
        wins[:, :, :, None],
        target[None, None, :, :, None, None],
        1 - target[None, None, :, :, None, None],
    ).astype(bool)
    counts = wins.sum(axis=2)
    rate = np.stack(
        [((1 - p) * counts[0] + p * counts[1]) / 128 for p in (0.1, 0.5, 0.9)]
    )
    delta = np.repeat(
        np.array([[-0.6, 2.6, 3], [1, 1, 3], [2.6, -0.6, 3]])[:, None] / 8, 2, axis=1
    )
    interval = np.repeat(delta[..., None], 2, axis=-1)
    draws = np.random.default_rng(827804).integers(8, size=(4096, 8))
    odd = (draws % 2).sum(axis=1)
    interval[..., 2, :] = np.quantile(
        12 * np.minimum(odd, 8 - odd) / 128, [0.025, 0.975]
    )
    passed = np.array([[False, False], [True, True], [False, False]])
    ordered = wins[..., 0][:, :, np.argsort(8 * group + kind)].reshape(2, 2, 2, 8, 8, 3)
    z = {
        "counts": counts,
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "useful": passed,
        "internal": passed,
        "bothLanguages": np.array([True, False]),
        "byLanguage": ordered.sum(axis=(3, 4)),
        "byKind": ordered.sum(axis=(2, 3)),
    }
    return actions, target, keep, group, kind, z


class PairRoutingVerifyTest(unittest.TestCase):
    def test_recover_all_answers_from_capture(self):
        args = _capture()
        _, _, h, base, _ = args
        out = _verify_model(*args, 0)
        self.assertTrue(h["audit"].any() and not h["audit"].all())
        for j in (0, 1):
            now = h["current"][j, 0, np.arange(128), base["repReply"][0]]
            past = h["past"][0, 0]
            np.testing.assert_array_equal(
                out[j, ..., 0, :], np.where(h["audit"][0, :, None, None], past, now)
            )
            np.testing.assert_array_equal(out[j, ..., 1, :], now)
            np.testing.assert_array_equal(out[j, ..., 2, :], past)
        # Even the unused current reply branch must be verified.
        h["current"][1, 0, 1, 1 - base["repReply"][0, 1], 3, 5] ^= True
        with self.assertRaises(AssertionError):
            _verify_model(*args, 0)

    def test_selection_cannot_see_other_outcome(self):
        args = _capture()
        _, _, h, _, z = args
        z["observed"] = ~z["observed"]
        with self.assertRaises(AssertionError):
            _verify_model(*args, 0)
        z["observed"] = ~z["observed"]
        h["audit"][0, 1] ^= True
        with self.assertRaises(AssertionError):
            _verify_model(*args, 0)

    def test_paired_statistics_and_splits(self):
        args = _cases()
        out = check(*args)
        self.assertEqual(set(out), set(args[-1]))
        args[0][...] ^= ~args[2][None, ..., None, None]
        check(*args)
        for key, values in out.items():
            corrupt = values.copy()
            if corrupt.dtype.kind == "b":
                corrupt.flat[0] = not corrupt.flat[0]
            else:
                corrupt.flat[-1] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(*args[:-1], {**out, key: corrupt})

    def test_malformed_panel(self):
        args = _cases()
        args[4].fill(0)
        with self.assertRaises(ValueError):
            check(*args)
