"""Synthetic Dory endpoints and text-only archive isolation."""

import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_cohort_collect as study
    import rtm_repair_memodaydory_cohort_pack as pack
    from rtm_repair_memodaydory_head_toy import fixture


@unittest.skipIf(torch is None, "requires torch")
class CollectionTests(unittest.TestCase):
    def test_endpoint_layout_no_write(self):
        cfg, weights, ids, loc, _ = fixture(torch.float32, 815902)
        net = study.Sites(cfg, weights, chunk=2)
        with patch.object(study.toggle.core, "YN", (1, 2)):
            baseline, _ = net.sites(ids, loc, ())
            row = study.capture(net, ids, loc, loc + 2, width=8)
            _, trace = net.sites(ids, loc, tuple(range(52)))
        np.testing.assert_array_equal(
            row["states"],
            torch.stack([trace[j] for j in (1, 16, 20, 22, 25, 27, 31, 42)]).numpy(),
        )
        np.testing.assert_array_equal(row["margin"], baseline.numpy())
        np.testing.assert_array_equal(row["lengths"], row["briefLengths"] + 2)

    def test_text_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.npz"
            valid = np.full((32, 3), "toy")
            for data in (
                {"text": valid, "key": [0]},
                {"text": valid[:31]},
                {"text": np.ones((32, 3))},
            ):
                np.savez(path, **data)
                with self.assertRaises(ValueError):
                    study.text_only(path, study.io.sha(path))
            np.savez(path, text=valid)
            with self.assertRaises(ValueError):
                study.text_only(path, "x")
            np.testing.assert_array_equal(
                study.text_only(path, study.io.sha(path)), valid
            )

    def test_bundle(self):
        with TemporaryDirectory() as tmp:
            bundles = []
            for index in range(2):
                folder = Path(tmp) / str(index)
                folder.mkdir()
                hashes = {}
                for name in study.QUESTIONS:
                    path = folder / (name + ".npz")
                    np.savez(path, text=np.full((32, 3), name))
                    hashes[name] = study.io.sha(path)
                with patch.dict(pack.QUESTIONS, hashes):
                    pack.build(folder)
                bundles.append((folder / "files.sha256").read_bytes())
            self.assertEqual(bundles[0], bundles[1])
            self.assertEqual(len(bundles[0].splitlines()), 4)
            with tarfile.open(folder / "code.tgz") as archive:
                names = archive.getnames()
                self.assertEqual(len(names), len(set(names)))
                self.assertTrue(
                    all(
                        n.endswith(".py") and "_cases" not in n and "_prepare" not in n
                        for n in names
                    )
                )
                self.assertIn(
                    "research/evaluations/rtm_repair_memodaydory_cohort_collect.py",
                    names,
                )
