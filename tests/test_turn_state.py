"""Self-contained synthetic unit tests with no public evaluation examples."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from turn_candidates import words
from turn_data import Field, Public
from turn_metrics import score, vocab
from turn_neural import View, intervene, tokenize
from turn_pointer import pointers, without_memory
from turn_state import METHODS, Tracker, evaluate, experiment, target, train_heads


def sample(i):
    name = f"Place{i}"
    d = Public(
        "demo",
        (
            Field("start", "Start city", False, ()),
            Field("end", "Destination city", False, ()),
        ),
        (
            ("USER", "From " + name),
            ("SYSTEM", "Any destination?"),
            ("USER", "Go there"),
            ("USER", "To West"),
            ("USER", "Actually to East"),
        ),
    )
    x = frozenset([name.lower()])
    return d, (
        (x, frozenset()),
        None,
        (x, frozenset(["west"])),
        (x, frozenset(["east"])),
    )


def view(d, rng):
    def matrix(n):
        return rng.normal(size=(n, 12)).astype("f")

    return View(
        matrix(len(d.fields)),
        [
            matrix(
                len(words(d.turns[j][1]))
                + (
                    len(words(d.turns[j - 1][1]))
                    if j and d.turns[j - 1][0] == "SYSTEM"
                    else 0
                )
            )
            for j in d.users
        ],
        matrix(len(d.users)),
    )


class TurnStateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng = np.random.default_rng(476101001)
        cls.training = [sample(i) for i in range(8)]
        cls.d, cls.y = sample(10)
        dialogs = [a for a, _ in cls.training] + [cls.d]
        views = [view(d, rng) for d in dialogs]
        cls.layer = SimpleNamespace(
            mlp=torch.nn.Tanh(), post_attention_layernorm=torch.nn.Identity()
        )
        runs, _ = pointers(cls.training, dialogs, views, cls.layer)
        cls.heads = train_heads(cls.training, views, runs)
        cls.v = views[-1]
        cls.runs = runs[-1]

    def test_target(self):
        self.assertEqual(
            [
                target(old, set(values))
                for old, values in [
                    ("a", ["a"]),
                    ("a", []),
                    ("", ["dontcare"]),
                    ("", ["x"]),
                ]
            ],
            [0, 1, 2, 3],
        )

    def test_bare(self):
        x = without_memory(np.ones((3, 54)))
        self.assertTrue((x[:, :39] == 1).all())
        self.assertTrue((x[:, 39:].reshape(3, 3, 5)[:, :, 2:] == 0).all())
        self.assertEqual(x.sum(), 135)

    def test_interventions(self):
        z = self.v.ends
        paths = intervene(self.layer, z, z, z, np.zeros(len(z), "f"))
        np.testing.assert_allclose(paths["late"] - paths["zero"], 0.25 * z, atol=1e-6)
        self.assertGreater(np.linalg.norm(paths["inside"] - paths["late"]), 0)

    def test_replay(self):
        r = evaluate(self.d, self.v, self.runs, self.heads)
        self.assertEqual(set(r), set(METHODS))
        self.assertEqual(r["inside"], r["replay"])
        m = score([(self.d, self.y)], [r])
        self.assertEqual(m["recent"]["injected"], 1)
        self.assertEqual(m["inside"]["replace"], 1)
        self.assertEqual(m["inside"]["turns"], 4)

    def test_persistent_failure(self):
        # Write first, then retain forever. The fault cannot correct itself.
        tr = Tracker(self.d, self.v, self.runs, "inside", None)
        decide = tr.decision

        def force(u, f, prev):
            cell, op, x = decide(u, f, prev)
            if not u:
                tr.method = "recent"
                cell, op, x = decide(u, f, prev)
                tr.method = "inside"
                return cell, op, x
            return prev[f], "keep", x

        tr.decision = force
        r = experiment(tr, {x: i for i, x in enumerate(vocab(self.d))})
        self.assertNotEqual(r["fault"][1:], r["base"][1:])
        self.assertEqual(r["undo"][1:], r["base"][1:])
        self.assertEqual(r["undo"][0], r["fault"][0])
        self.assertEqual(r["snapshot"][1], r["base"][0])

    def test_boundaries(self):
        def tok(text, **kwargs):
            return {
                "input_ids": list(map(ord, text)),
                "offset_mapping": [(i, i + 1) for i in range(len(text))],
            }

        ids, contexts, ends = tokenize(tok, self.d)
        self.assertEqual(len(contexts[1]), 4)
        self.assertEqual(len(contexts[2]), 2)
        self.assertTrue(all(max(c) < e for c, e in zip(contexts, ends, strict=True)))
        self.assertEqual(ids[contexts[0][0]], ord("m"))
