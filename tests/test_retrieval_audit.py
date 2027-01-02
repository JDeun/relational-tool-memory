"""Synthetic counterexamples to checking only balanced differences and swapped pairs."""

import hashlib
import unittest
from unittest.mock import Mock

import numpy as np
import rtm_retrieval_audit as audit


def fixture(name):
    rng = np.random.default_rng(5892)
    records, queries, ids, direct, links = [], [], [], [], []
    for tool in range(28):
        a, b = f"alpha {tool}\nB. embedded", f"beta {tool}"
        records.extend([a, b])
        for j in range(4):
            note = f"example {tool} description {j}"
            records.append(note)
            queries.append(f"Problem: {note}\nWhich error code, A or B?\nAnswer:")
            ids.append([6 * tool + j + 2, 6 * tool + j % 2, 6 * tool + 1 - j % 2])
            for rev, (first, second) in enumerate(((a, b), (b, a))):
                direct.append(
                    f"Problem: {note}\nWhich error message fits?\n"
                    f"A. {first}\nB. {second}\nAnswer:"
                )
                links.append([2 * tool + rev, 2 * tool + 1 - rev])
    order = rng.permutation(224)
    header = np.array([7, 12])
    theta = rng.normal(size=(112, 3)).repeat(2, axis=0)[order]
    text = {
        "records": np.array([f"Text: {s}\nMeaning:" for s in records]),
        "prompts": np.array(queries),
        "ids": np.array(ids),
        "direct": np.array(direct)[order],
        name + "Header": header,
        name + "Theta": theta,
    }
    lengths = rng.integers(8, 15, size=224)
    active = rng.integers(3, 8, size=224)
    margins, tokens, saved = [], [], []
    for length, n, w in zip(lengths, active, theta, strict=True):
        x = rng.uniform(-1, 1, n).astype(np.float32)
        x[0], x[-1] = 1, -1
        margins.append(np.pad(x, (0, length - n)))
        tokens.append(np.pad(header, (0, length - 2)))
        gap = np.arctanh(np.clip(x.astype(float), -1 + 1e-6, 1 - 1e-6))
        saved.append(gap[2:].mean() * w[0] + gap[:2].mean() * w[1] + gap[-1] * w[2])
    rows = {
        "recordIds": np.unique(text["ids"][:, 1:]),
        "links": np.array(links)[order],
        "lengths": lengths,
        "counts": np.stack([active, np.zeros_like(active)], 1),
        "tokens": np.concatenate(tokens),
        "margins": np.concatenate(margins),
        "signal": np.array(saved),
    }
    run, block = {"qwen": (5888, 12), "gemma": (5889, 17)}[name]
    metadata = {
        "name": name,
        "run": run,
        "depth": block * 2 + int(name == "gemma"),
        "blockIndex": block,
        "scale": 0.05,
        "labels": [1, 2],
        "revision": "sample",
        "ordinary": [6, 0],
        "restored": 0,
        "keyBytes": 4096,
    }
    return text, rows, metadata, {**metadata, "run": run - 17}


class RetrievalAuditTest(unittest.TestCase):
    def test_valid_shuffled_displays(self):
        for name in ("qwen", "gemma"):
            self.assertLess(audit.verify(name, *fixture(name)), 1e-10)

    def test_bias_that_cancels_under_pairing(self):
        text, rows, meta, previous = fixture("qwen")
        pair = np.nonzero(rows["links"].min(axis=1) == 0)[0]
        rows["signal"][pair] += 0.01
        with self.assertRaisesRegex(ValueError, "unpaired"):
            audit.verify("qwen", text, rows, meta, previous)

    def test_wrong_tool_preserving_orientation_and_unique_ids(self):
        text, rows, meta, previous = fixture("gemma")
        links = rows["links"]
        links[links < 4] ^= 2
        np.testing.assert_array_equal(np.unique(links), np.arange(56))
        with self.assertRaisesRegex(ValueError, "key assignment"):
            audit.verify("gemma", text, rows, meta, previous)

    def test_address_malformed_or_reversed(self):
        for index in (-1, 56, 1):
            text, rows, meta, previous = fixture("qwen")
            rows["links"][0, :] = index
            with self.assertRaises(ValueError):
                audit.verify("qwen", text, rows, meta, previous)
        text, rows, meta, previous = fixture("qwen")
        rows["links"] = rows["links"][:, ::-1]
        with self.assertRaisesRegex(ValueError, "key assignment"):
            audit.verify("qwen", text, rows, meta, previous)

    def test_causal_span_and_finite_signal(self):
        for key, i, value in (
            ("margins", -1, 0.01),
            ("tokens", 0, 32),
            ("signal", 4, np.nan),
            ("margins", 1, 1.1),
        ):
            text, rows, meta, previous = fixture("gemma")
            rows[key][i] = value
            with self.assertRaises(ValueError):
                audit.verify("gemma", text, rows, meta, previous)

    def test_a_matching_reference_is_insufficient(self):
        text, rows, meta, previous = fixture("gemma")
        for key, value in (
            ("blockIndex", 12),
            ("ordinary", [6, 1]),
            ("scale", 0.1),
            ("restored", 1),
        ):
            with self.assertRaises(ValueError):
                audit.verify(
                    "gemma", text, rows, {**meta, key: value}, {**previous, key: value}
                )
        with self.assertRaises(ValueError):
            audit.verify("gemma", text, rows, meta, {**previous, "labels": [2, 1]})

    def test_pin_covers_exact_manifest_bytes(self):
        path = Mock()
        path.read_bytes.return_value = raw = b'{"version": 1}'
        pin = hashlib.sha256(raw).hexdigest()
        self.assertEqual(audit.manifest(path, pin), {"version": 1})
        path.read_bytes.return_value += b" "
        with self.assertRaisesRegex(ValueError, "manifest"):
            audit.manifest(path, pin)
