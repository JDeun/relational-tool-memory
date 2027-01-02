"""R6619 pinned input audit and synthetic checks of R6620 through R6624."""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_span_accuracy as accuracy
import rtm_repair_span_capture as capture
import rtm_repair_span_data as data
import rtm_repair_span_gate as gate
import rtm_repair_span_uncertainty as uncertainty
import torch


class SpanInputTest(unittest.TestCase):
    def test_pinned_prefixes_and_four_way_balance(self):
        z = data.io.load(data.DEST, data.PINS[6619])
        text = z["prefix"]
        self.assertEqual(text.shape, (240,))
        self.assertEqual(len(set(text)), 240)
        for line in text:
            self.assertTrue(line.endswith("\n"))
            for marker in ("\nA. ", "\nB. ", "\nAnswer:"):
                self.assertNotIn(marker, line)

        vocab = set()
        for offset, source, questions in (
            (0, data.train, data.TRAIN),
            (120, data.held, (data.EN, data.KO)),
        ):
            count = len(questions[0])
            wording = set(np.asarray(questions).flat)
            self.assertEqual(len(wording), 4 * count)
            self.assertTrue(vocab.isdisjoint(wording))
            vocab.update(wording)
            # Independently reconstruct the body from the ordered source text.
            # j//2 gives literal order and k gives priority, independent of the
            # shuffled row number and of the two displayed option orders.
            bodies = {
                f"{source.base.tools.FAMILIES[f]} update. {s}": (f, j % 2, j // 2, k)
                for f, family in enumerate(source.PAIRS)
                for j, pair in enumerate(family)
                for k, s in enumerate(pair)
            }
            seen = Counter()
            for i in range(48):
                first, q0 = text[offset + i].splitlines()
                second, q1 = text[offset + 48 + i].splitlines()
                self.assertEqual(first, second)
                f, lang, mention, priority = bodies.pop(first)
                style = (f + 2 * lang) % count
                self.assertEqual((q0, q1), questions[lang][style])
                seen[lang, style, mention, priority] += 1
                if offset:
                    self.assertEqual(
                        (z["family"][i], z["language"][i], z["style"][i]),
                        (f, lang, style),
                    )
            self.assertFalse(bodies)
            self.assertEqual(
                seen,
                Counter({key: 6 // count for key in np.ndindex(2, count, 2, 2)}),
            )
            for line in text[offset + 96 : offset + 120]:
                self.assertEqual(len(line.splitlines()), 1)

        for start, key in ((120, "current"), (168, "literal"), (216, "ordinary")):
            for i, (forward, reverse) in enumerate(z[key]):
                prefix = text[start + i]
                left, a, b, end = forward.rsplit("\n", 3)
                self.assertEqual(left + "\n", prefix)
                self.assertTrue(a.startswith("A. ") and b.startswith("B. "))
                self.assertEqual(end, "Answer:")
                self.assertEqual(reverse, prefix + f"A. {b[3:]}\nB. {a[3:]}\nAnswer:")

    def test_span_boundary_and_hook_cleanup(self):
        # A tokenizer may merge the boundary newline with the question.
        ids = {
            "body\n": [1, 3, 8],
            "body\nask\n": [1, 3, 10, 14, 21],
            "일반\n": [1, 7, 9, 15],
            "body\n\n": [1, 3, 8, 8],
        }

        def tokenize(s, return_tensors):
            self.assertEqual(return_tensors, "pt")
            return SimpleNamespace(input_ids=torch.tensor([ids[s]]))

        prompts = np.array(["body\nask\n", "일반\n"])
        self.assertRaises(ValueError, capture.offsets, tokenize, ["body\n\n"])
        layers = [torch.nn.Identity() for _ in range(4)]
        layers[-1].mlp = torch.nn.Identity()

        def language_model(input_ids, **kwargs):
            state = layers[2](input_ids.float().unsqueeze(-1))
            layers[-1].mlp(2 * state + 1)

        language_model.layers = layers
        model = SimpleNamespace(model=SimpleNamespace(language_model=language_model))
        batches = [([i], torch.tensor([ids[prompts[i]]])) for i in (1, 0)]
        last = np.array([[21.0], [15.0]])
        raw = {"middle": last, "mlpInput": 2 * last + 1}

        def capture_last(net, tok, name, texts):
            np.testing.assert_array_equal(texts, prompts)
            if name == "qwen":
                for _, tokens in batches:
                    net.model.language_model(input_ids=tokens)
            return {}, raw

        with (
            patch.object(capture.cap.read, "batches", return_value=batches),
            patch.object(capture.cap, "capture", side_effect=capture_last),
            patch("builtins.print"),
        ):
            for name, extract in (
                ("gemma", capture.gemma_spans),
                ("qwen", capture.qwen_spans),
            ):
                with self.subTest(name=name):
                    rows = extract(model, tokenize, name, prompts)
                    np.testing.assert_array_equal(rows["lengths"], [[5, 3], [4, 4]])
                    np.testing.assert_array_equal(rows["middle_last"], last)
                    np.testing.assert_array_equal(rows["middle_mean"][:, 0], [15, 8])
                    np.testing.assert_array_equal(rows["mlpInput_mean"][:, 0], [31, 17])
                    np.testing.assert_array_equal(rows["middle_diff"][:, 0], [7.5, 8])
                    self.assertFalse(layers[2]._forward_pre_hooks)
                    self.assertFalse(layers[-1].mlp._forward_pre_hooks)


def primal(x):
    """Fit a penalized least-squares problem including an unpenalized constant."""
    x = x - x[:120].mean(0)
    x = x / np.maximum(np.sqrt((x * x).sum(1, keepdims=True)), 1e-15)
    width = x.shape[1]
    design = np.column_stack([x, np.ones(240)])
    penalty = np.column_stack([np.eye(width) * np.sqrt(0.1), np.zeros(width)])
    y = np.r_[np.ones(48), -np.ones(72), np.zeros(width)]
    coef = np.linalg.lstsq(np.vstack([design[:120], penalty]), y, rcond=None)[0]
    return design[120:] @ coef


class SpanGateTest(unittest.TestCase):
    def test_independent_fits_and_held_isolation(self):
        rng = np.random.default_rng(662200)
        prefixes = np.array(
            ["".join(rng.choice(list("aAbc"), 8)) + "\n" for _ in range(240)]
        )
        u = {k: rng.normal(size=(240, 6)) for k in gate.FIELDS}
        u["lengths"] = rng.integers([60, 4], [100, 50], size=(240, 2))
        scores = gate.classify(u, prefixes)
        counts = [Counter(zip(s, s[1:], s[2:])) for s in np.char.lower(prefixes)]
        vocab = sorted(set().union(*counts[:120]))
        grams = np.array([[row[g] for g in vocab] for row in counts])
        sizes = u["lengths"] / u["lengths"][:120].std(0)
        expected = [primal(x) for x in [*(u[k] for k in gate.FIELDS), grams, sizes]]
        np.testing.assert_allclose(scores[:6], expected, atol=1e-11, rtol=0)
        np.testing.assert_array_equal(scores[6:], [np.ones(120), -np.ones(120)])

        # Change only other evaluation rows, including all general questions.
        for field in gate.FIELDS:
            u[field][121:] *= 1000
        u["lengths"][121:] *= 300
        prefixes[121:] = "ΩΩΩ\n"
        again = gate.classify(u, prefixes)
        np.testing.assert_allclose(again[:, 0], scores[:, 0], rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            gate.classify(u, np.char.add(prefixes, "A. leaked"))
        u["lengths"][0] = [10, 11]
        with self.assertRaises(ValueError):
            gate.classify(u, prefixes)

    def test_strict_activation_with_no_archives(self):
        self.assertEqual(gate.HEADS, accuracy.METHODS)
        score = np.zeros((8, 120))
        score[:, :3] = [-1e-14, 0, 1e-14]
        pins = {k: str(k) for k in range(6619, 6623)}
        with (
            patch.object(gate, "PINS", pins),
            patch.object(gate.io, "load", return_value={"prefix": None}),
            patch.object(gate, "classify", return_value=score),
        ):
            _, y = gate.report()
        self.assertEqual(y["active"].shape, (2, 8, 120))
        np.testing.assert_array_equal(y["active"], y["score"] > 0)
        z = {"language": np.repeat([0, 1], 24), "style": np.tile(np.arange(6), 8)}
        with (
            patch.object(accuracy, "PINS", pins),
            patch.object(accuracy.io, "load", side_effect=[z, y, z, y]),
        ):
            accuracy.report()
            y["active"][0, 0, 1] = True
            self.assertRaises(AssertionError, accuracy.report)

    def test_wording_errors_do_not_cancel_in_paired_accuracy(self):
        lang = np.tile([0, 1], 24)
        style = np.tile(np.repeat(np.arange(6), 2), 4)
        cell = np.flatnonzero((lang == 1) & (style == 3))
        active = np.zeros((2, 8, 120), bool)
        active[:, 0, :48] = True
        active[:, 0, 96] = True
        active[:, 0, cell[:2]] = False
        active[:, 0, 48 + cell[2:]] = True
        active[1, 0, 97] = True
        grade = accuracy.grade(active, lang, style)
        self.assertEqual(grade["passed"].tolist(), [True, False])
        np.testing.assert_array_equal(
            grade["template"][0, 0, 1, 3], [0.5, 0.5, 0.5, 0.0]
        )
        np.testing.assert_array_equal(grade["template"][0, 0, 0], np.ones((6, 4)))
        np.testing.assert_array_equal(grade["overall"][:, 0, 3], [44 / 48] * 2)
        style[cell[0]] = 4
        self.assertRaises(ValueError, accuracy.grade, active, lang, style)

    def test_shared_resampling_by_language_and_wording(self):
        template = np.random.default_rng(662401).random((2, 8, 2, 6, 4))
        got = uncertainty.bootstrap(template)
        draws = np.random.default_rng(662401).integers(6, size=(10000, 2, 6))
        np.testing.assert_array_equal(got["draw"], draws)
        counts = np.stack([(draws == i).sum(-1) for i in range(6)], -1)
        mean = np.einsum("rlt,mhlta->mhar", counts, template) / 12
        expected = np.stack(
            [
                mean[:, 0, 2],
                mean[:, 0, 2] - mean[:, 1, 2],
                mean[:, 0, 2] - mean[:, 4, 2],
                mean[:, 0, 3],
            ],
            1,
        )
        np.testing.assert_allclose(got["sample"], expected, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            got["interval"],
            np.percentile(expected, [2.5, 97.5], axis=-1),
            atol=1e-14,
            rtol=0,
        )
