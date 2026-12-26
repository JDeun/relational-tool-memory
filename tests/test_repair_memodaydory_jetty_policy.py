"""JETTY pipeline smoke test on hand-crafted tensors. No generator or model."""

import contextlib
import io
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:
    torch = None
if torch is not None:
    import rtm_repair_memodaydory_cove_exact as exact
    import rtm_repair_memodaydory_jetty_calls as c
    import rtm_repair_memodaydory_jetty_check as check
    import rtm_repair_memodaydory_jetty_grade as grade
    import rtm_repair_memodaydory_jetty_policy as p
    import rtm_repair_memodaydory_jetty_worker as worker


def training():
    history = []
    labels = []
    branches = []
    for j in range(128):
        bits = [j // 8 % 2, j // 4 % 2, j // 6 % 2, j // 7 % 2]
        labels.append(bits)
        paired = [[[1, 1 ^ b ^ int(k == 2)] for k in range(3)] for b in bits[:3]]
        bad = [0, 1, 1 + j // 4 % 2, 3][j % 4]
        paired.append([[0, bits[3] ^ int(k < bad)] for k in range(3)])
        history.append([*paired, j % 4, [0, 0, 1]])
        branches.append([[0, b ^ int(j % 5 == 0)] for b in bits])
    return (
        history,
        branches,
        {
            "latent": labels,
            "active": [j % 2 for j in range(96)],
            "roles": [[j % 2, j // 3 % 2] for j in range(96)],
        },
    )


def seal(root, stage, *files):
    names = (stage + ".npz", stage + ".json", *files)
    (root / (stage + ".sha256")).write_text(
        "".join(worker.io.sha(root / f) + "  " + f + "\n" for f in names)
    )


@unittest.skipIf(torch is None, "Optional CPU Torch")
class Jetty(unittest.TestCase):
    def test_conditional(self):
        hist, branches, t = training()
        law, new = p.fit(hist, branches, t["latent"])
        self.assertEqual(list(np.sign(0.5 - law[3:7])), [1, 1, 0, -1])
        self.assertTrue(np.allclose(new, 27 / 130))
        state, idx = p.panel(hist, law, "internal")
        self.assertEqual(len(idx), 6144)
        self.assertEqual(list(idx[:12]), list(range(12)))
        np.testing.assert_array_equal(idx[-12:], np.arange(84, 96))
        np.testing.assert_allclose(state[0, :3], state[12, :3])
        self.assertAlmostEqual(state[0, 3] + state[12, 3], 1)
        self.assertAlmostEqual(state[0, 2] + state[24, 2], 1)
        for arm in ("nuisance", "restored"):
            np.testing.assert_array_equal(state, p.panel(hist, law, arm)[0])
        self.assertTrue(np.all(p.panel(hist, law, "withdrawn")[0][:, 3] == 0.5))
        np.testing.assert_allclose(
            state[:, 3], 1 - p.panel(hist, law, "edited")[0][:, 3]
        )

    def test_exact(self):
        for inp in (
            (1, 3, 3, 2, 0, 4),
            (4, 0, 4, 2, 4, 0),
            (0, 0, 3, 1, 2, 3),
            (2, 2, 2, 2, 2, 2),
            (3, 1, 0, 2, 0, 4),
        ):
            a = [F(k, 4) for k in inp]
            rows = exact.exact(a[:4], a[4:])
            _, _, _, post, acc, loss = p.common.action_grid(
                np.array([inp[:4]]) / 4, np.array([inp[4:]]) / 4, p.common.NOISE
            )
            for i, row in enumerate(rows):
                np.testing.assert_allclose(
                    [*post[0, i], acc[0, i], loss[0, i]],
                    list(map(float, row[1:])),
                    atol=1e-14,
                )
            self.assertEqual(p.common.pick(acc, loss, "internal")[0], exact.pick(rows))
            self.assertEqual(p.common.pick(acc, loss, "skip")[0], 4)
            self.assertIn(p.common.pick(acc, loss, "effects")[0], (0, 1, 4))

    def test_only_selected(self):
        class Probe:
            def __getitem__(self, k):
                if k != "3":
                    raise AssertionError
                return [0, 1]

        for j in (0, 12, 24, 36):
            self.assertEqual(p.common.response([Probe()], j, "3"), 1 ^ (j // 12 % 2))
        self.assertEqual(p.common.response([], 0, "4"), 0)
        with self.assertRaises(ValueError):
            c.visits({})

    def test_full_synthetic_replay(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            rng = np.random.default_rng(42001)
            read = rng.normal(size=(192, 2, 2, 64))
            cache = {
                "text": rng.normal(size=(192, 2, 4, 12)),
                "soft": read,
                "base": rng.normal(size=(192, 64)),
                "fixed": read / 2,
                "folded": read.copy(),
                "lengths": np.arange(192) + 1,
                "generalIdentity": np.array(True),
                "replay": np.array(True),
            }
            cache.update(
                changed=np.ones((2, 2)),
                maxStateError=np.array(0.0),
                maxReadError=np.array(0.0),
                maxSuppressionChange=np.array(1.0),
            )
            hist, branches, t = training()
            c.emit(
                root, "history", {"train": hist, "validation": hist[64:] + hist[:64]}
            )
            c.emit(root, "branches", branches)
            c.emit(root, "train", t)
            c.emit(root, "prompts", {})
            worker.save(root, "capture", root, ["prompts.json"], cache)
            seal(root, "capture")
            worker.select(root, root)
            seal(root, "policy", "choices.json")
            choices = c.read(root, "choices")
            for arms in choices.values():
                self.assertEqual(set(arms["skip"]), {"4"})
                self.assertLessEqual(set(arms["effects"]), set("014"))
            probes = [{k: [1, 0] for k in names} for names in c.visits(choices)]
            c.emit(root, "probes", probes)
            worker.answer(root, root)
            seal(root, "forecast", "predictions.json")
            labels = t["latent"][64:] + t["latent"][:64]
            target = {"latent": labels, "stale": [i % 2 for i in range(128)]}
            c.emit(root, "targets", target)
            worker.replay(root, root)
            predictions = c.read(root, "predictions")
            stats = c.read(root, "stats")
            report = grade.grade(
                target, hist[64:] + hist[:64], choices, predictions, stats
            )
            check._summary(report, stats, choices, predictions)
            self.assertTrue(report["mechanism"])
            self.assertFalse(report["strictAccuracy"])
            for seed in grade.SEEDS:
                for arm in ("folded", "restored", "nuisance", "erased"):
                    ref = "direct" if arm == "erased" else "internal"
                    self.assertEqual(predictions[seed][arm], predictions[seed][ref])
                verdict = predictions[seed]["internal"]["bits"]
                truth = p.common.digits(p.common.targets(labels))
                self.assertEqual(
                    sum(a == b for a, b in zip(verdict, truth, strict=True)),
                    report["seeds"][seed]["scores"]["internal"]["correct"],
                )
            with self.assertRaises(ValueError):
                worker.select(root, root)
            with self.assertRaises(ValueError):
                worker.answer(root, root)
            (root / "choices.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                worker.replay(root, root)
