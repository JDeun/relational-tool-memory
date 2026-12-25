"""No observations here. Verify the seal order and intervention keys with fake tools."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_grid_call as c


class Sequence(unittest.TestCase):
    def test_once(self):
        def fake(t, x, k):
            return {
                "t": t,
                "x": x,
                "k": k,
                "y": bool((x ^ t ^ k) % 2),
                "raw": "synthetic",
            }

        with (
            TemporaryDirectory() as tmp,
            patch.object(c, "acquire", side_effect=fake) as stub,
        ):
            folder = Path(tmp)
            for name in c.STAGES[:6]:
                c.stage_write(folder, name)
            self.assertEqual(stub.call_count, 96)
            with self.assertRaises(FileExistsError):
                c.stage_write(folder, "first")
            with self.assertRaises(FileNotFoundError):
                c.stage_write(folder, "pilot")
            q = folder / "questions.npz"
            np.savez(q, pick=np.tile([0, 1], (8, 1)))
            (folder / "pass.json").write_text(json.dumps({"questions": c.sha(q)}))
            for name in c.STAGES[6:]:
                c.stage_write(folder, name)
            self.assertEqual(stub.call_count, 128)
            self.assertEqual(len({tuple(a.args) for a in stub.call_args_list}), 128)
            data = c.load(folder)
            for t, d in enumerate(c.draw()):
                self.assertEqual(d["held"][0] ^ 7, d["held"][1])
                self.assertEqual(
                    {x for x, _, _ in c.evidence(data, t)},
                    set(range(8)) - set(d["held"]),
                )
            (folder / "second.json").write_text(
                (folder / "second.json").read_text() + " "
            )
            with self.assertRaises(ValueError):
                c.load(folder)
