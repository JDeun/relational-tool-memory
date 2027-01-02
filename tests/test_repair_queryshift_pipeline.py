"""R7252–60. Exercise the full workflow without loading scored tickets."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import rtm_repair_queryshift_run as run
import rtm_repair_queryshift_verify as check
import rtm_repair_shiftbound_verify as bound
from test_repair_reliant_run import Net, tok
from test_repair_valuegrid import _inputs


class Development(unittest.TestCase):
    def test_reports_and_blindness(self):
        p = check.p
        data, old, fixed, alpha, estimate, mass = _inputs(perturb=False)
        trial = p.old.decide(data, fixed, [old, old], alpha, estimate)
        allowed = data | {
            "route": data["index"][:, :2].copy(),
            "variant": data["historyIndex"][:, 3].copy(),
        }
        with redirect_stdout(StringIO()):
            new = run.capture(Net(), tok, [1, 2], allowed, "cpu")
        new.update(
            ordinaryError=np.zeros(24),
            ordinaryFirst=np.arange(24),
            ordinaryLast=np.arange(24),
        )
        src = p.src
        files = {
            p.old.old.cal.file(7160, "score"): (7160, {"mass": mass}),
            src.source.DEST: (7225, data),
            p.old.DEST: (7231, trial),
        }
        for i, name in enumerate(src.MODELS):
            files[src.source.file(7226 + i, name)] = 7226 + i, old
            files[src.file(7253 + i, name)] = 7253 + i, new
        pins = {
            n: f"synthetic-{n}"
            for n in (7160, 7225, 7226, 7227, 7231, *range(7252, 7261))
        }
        reads = set()

        def load(path, pin):
            n, arrays = files[path]
            self.assertEqual(pin, pins[n])
            reads.add(pin)
            return arrays

        with (
            patch.dict(src.PINS, pins, clear=True),
            patch.object(src.io, "load", load),
            patch.object(check.score, "LOCK", pins[7255]),
            patch.object(bound.score, "LOCK", pins[7258]),
        ):
            for n, module in (
                (7252, src),
                *enumerate((p, check.score, check, bound.p, bound.score, bound), 7255),
            ):
                reads.clear()
                meta, arrays = module.report()
                self.assertEqual(meta["run"], n)
                self.assertEqual(
                    meta["registration"], src.REG if n < 7258 else bound.p.REG
                )
                self.assertCountEqual(meta["sources"], reads)
                files[module.DEST] = n, arrays
            self.assertTrue(files[check.DEST][1]["passed"].all())
            blind = data["index"].copy()
            blind[:, 2] = 1 - blind[:, 2]
            with patch.dict(data, {"index": blind}):
                for module in (p, bound.p):
                    _, values = module.report()
                    for key, y in values.items():
                        np.testing.assert_array_equal(files[module.DEST][1][key], y)
            altered = new["signal"].copy()
            altered[9, 0, 0, 0] += 0.02
            with (
                patch.dict(new, {"signal": altered}),
                self.assertRaisesRegex(ValueError, "signal"),
            ):
                check.report()
