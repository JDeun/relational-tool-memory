"""Cross-check historical input alignment without any scoring or model calls."""

import unittest

import numpy as np
import rtm_context_novel_plan as novel
import rtm_exemplar_data as m


class ExemplarData(unittest.TestCase):
    def test_seeded_routing_and_separation(self):
        note, message = m.routing()
        self.assertEqual(note.shape, (40, 4))
        self.assertEqual(message.shape, (40, 2))
        rng = np.random.default_rng(593101)
        for i in range(40):
            np.testing.assert_array_equal(note[i], rng.permutation(4))
            np.testing.assert_array_equal(message[i], rng.permutation(2))
        note[0] = -1
        self.assertTrue((m.routing()[0] >= 0).all())
        for invalid in (-1, 2, 0.5, True, "qwen"):
            with self.assertRaises(ValueError):
                m.build(invalid)

    def test_lookup_by_exact_text_matches_every_tensor(self):
        original = novel.io.load(novel.plan.data.TEXT, novel.plan.SOURCE)
        replacement = novel.io.load(novel.data.TEXT, novel.TEXT)
        note_id, message_id = m.routing()
        for i, name in enumerate(("qwen", "gemma")):
            base = novel.io.load(
                novel.plan.file(5839 + i, "read-" + name), novel.plan.READ[i]
            )
            held = novel.io.load(
                novel.plan.file(5849 + i, "novel-" + name), novel.LOCKS[i]
            )
            x = m.build(i)
            self.assertEqual(
                set(x),
                {
                    "notes",
                    "messages",
                    "noteH",
                    "errorH",
                    "prompts",
                    "mlpInput",
                    "residual",
                    "gate",
                    "logits",
                },
            )
            self.assertEqual(x["gate"].shape, (40, 4, 2, (0, 256)[i]))
            self.assertEqual(x["logits"].shape, (40, 4, 2, 2))
            self.assertEqual(m.metadata(i)["name"], name)
            self.assertEqual(len(m.metadata(i)["question"]["tokenIds"]), 2)
            # Use exact archived strings to find rows independently of the inverse permutations.
            records = {
                s: base["record_mlpInput"][j] for j, s in enumerate(original["records"])
            }
            for j, idx in enumerate(held["records"]):
                records[replacement["records"][idx]] = held["repl_record_mlpInput"][j]
            self.assertEqual(len(records), 240)
            self.assertEqual(len(set(x["prompts"].flat)), 320)
            for key, dest in (("messages", "errorH"), ("notes", "noteH")):
                expected = np.stack(
                    [records[f"Text: {s}\nMeaning:"] for s in x[key].flat]
                )
                np.testing.assert_array_equal(
                    x[dest], expected.reshape(*x[key].shape, -1)
                )
            for key in ("mlpInput", "residual", "gate", "logits"):
                by_prompt = {s: base[key][j] for j, s in enumerate(original["prompts"])}
                for j, idx in enumerate(held["rows"]):
                    by_prompt[replacement["prompts"][idx]] = held["repl_" + key][j]
                self.assertEqual(len(by_prompt), 320)
                expected = np.stack([by_prompt[s] for s in x["prompts"].flat])
                np.testing.assert_array_equal(
                    x[key], expected.reshape(40, 4, 2, expected.shape[-1])
                )
            for tool in range(40):
                text = original if tool < 28 else replacement
                local = tool if tool < 28 else tool - 12
                order = novel.plan.data.orders()[1]
                for q, d in np.ndindex(4, 2):
                    idx = 8 * local + 2 * note_id[tool, q] + message_id[tool, d]
                    row = np.flatnonzero(order == idx).item()
                    self.assertEqual(x["prompts"][tool, q, d], text["prompts"][row])
                    addresses = text["ids"][row]
                    expected = [
                        x["notes"][tool, q],
                        x["messages"][tool, d],
                        x["messages"][tool, 1 - d],
                    ]
                    np.testing.assert_array_equal(
                        text["records"][addresses],
                        [novel.plan.data.isolate(s) for s in expected],
                    )

    def test_rejects_substitution_and_misindexed_rows(self):
        first, base, second, extra = [
            m.io.load(path, lock) for path, lock in m._sources(0)
        ]
        for key in ("rows", "records"):
            with self.assertRaises(AssertionError):
                m._assemble(first, base, second, {**extra, key: extra[key][::-1]})
        row = extra["rows"][0]
        second["prompts"][row] = "not the archived prompt"
        with self.assertRaisesRegex(ValueError, "Prompt does not match"):
            m._assemble(first, base, second, extra)
