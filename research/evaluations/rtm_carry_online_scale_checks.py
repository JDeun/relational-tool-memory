"""R2093–94. Rehearse the entire scale comparison using the 0.8B archive twice."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_scale_score as run
import torch


class ScaleReplay(unittest.TestCase):
    def test_replica(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        study = run.study
        model = study.model
        transfer = study.transfer
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(transfer, "PATH", Path(tmp) / "fixture.npz"),
            patch.object(study, "PATH", Path(tmp) / "output.npz"),
            patch.object(transfer.size, "REVISION", "fixture"),
        ):
            with np.load(model.PATH) as f:
                scores = f["scores"][[model.NAMES.index(k) for k in transfer.KINDS]]
                np.savez(
                    transfer.PATH,
                    weights=f["weights"],
                    source=f["source"],
                    names=transfer.KINDS,
                    checks=f["checks"],
                    ordinary=f["ordinary"],
                    revision="fixture",
                    scores=scores,
                    scale=np.ones(2),
                    seconds=np.ones(4),
                )
            doc = study.prepare(model.sha(transfer.PATH))
            np.testing.assert_array_equal(doc["forecast"][:2], doc["forecast"][2:])
            np.savez(study.PATH, **doc)
            result = run.report(model.sha(study.PATH))
            self.assertEqual(result["rows"]["small1"], result["rows"]["large1"])
            self.assertFalse(result["pass"])
            self.assertEqual(
                result["rows"]["large4"]["gain"]["small4"]["recovered"]["bounds"],
                [0.0, 0.0],
            )
