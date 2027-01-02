"""Test only generated toy endpoints, synthetic counters and packaging."""

import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_site_pack as bundle
    import rtm_repair_memodaydory_site_run as run
    from rtm_repair_memodaydory_head_toy import fixture


@unittest.skipIf(torch is None, "requires torch")
class SiteCollection(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def test_physical_samples_and_independent_endpoint_child(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 76101)
        p, e = run.Profile(cfg, w), run.Sites(cfg, w)
        with (
            patch.object(run.train, "compact", return_value=(ids, loc, loc)),
            patch.object(torch, "set_num_threads"),
            patch.object(run.bridge, "rss", return_value=8 * 1024),
            patch.object(run, "perf_counter_ns", side_effect=range(500, 554)),
            patch.object(
                run.resource,
                "getrusage",
                side_effect=[SimpleNamespace(ru_maxrss=i) for i in range(53)],
            ),
        ):
            run.worker(p, (), self.folder / "profile-0.npz")
            run.worker(e, (), self.folder / "endpoint-0.npz")
        with np.load(self.folder / "profile-0.npz", allow_pickle=False) as f:
            profile = dict(f)
        with np.load(self.folder / "endpoint-0.npz", allow_pickle=False) as f:
            endpoint = dict(f)
        self.assertNotIn("states", profile)
        self.assertNotIn("peak", endpoint)
        self.assertEqual(endpoint["states"].shape, (52, 8, 8))
        np.testing.assert_array_equal(profile["ns"], np.arange(1, 54))
        np.testing.assert_array_equal(
            profile["peak"], np.maximum(8, np.arange(53)) * 1024
        )
        self.assertEqual(
            profile["profile_margin"].tobytes(), endpoint["margin"].tobytes()
        )
        with self.assertRaises(RuntimeError):
            p._sample(52)

    def test_full_schedule_and_aggregate(self):
        meta = {
            "lengths": np.arange(1, 129, dtype=np.int64).reshape(2, 8, 8),
            "briefLengths": np.arange(1, 65, dtype=np.int64).reshape(8, 8),
        }
        self.assertEqual(run.ORDER, (*range(8), 0))
        self.assertEqual(run.KINDS, ("profile", "endpoint"))
        for i, b in enumerate(run.ORDER):
            lengths = {
                "lengths": meta["lengths"][1, b],
                "briefLengths": meta["briefLengths"][b],
            }
            profile = {
                "baseline": np.asarray(10, np.int64),
                "ns": np.arange(1, 54, dtype=np.int64),
                "peak": np.full(53, 13, np.int64),
                "profile_margin": np.full(8, b, np.float32),
                **lengths,
            }
            endpoint = {
                "states": np.full((52, 8, 8), b, np.float32),
                "margin": np.full(8, b, np.float32),
                **lengths,
            }
            np.savez(self.folder / f"profile-{i}.npz", **profile)
            np.savez(self.folder / f"endpoint-{i}.npz", **endpoint)
        result = run.aggregate(self.folder, meta, width=8)
        self.assertEqual(result["states"].shape, (9, 52, 8, 8))
        self.assertEqual(result["baseline"].shape, (9,))
        np.testing.assert_array_equal(result["states"][:, 0, 0, 0], run.ORDER)
        np.testing.assert_array_equal(result["profile_margin"], result["margin"])
        for key, val in (
            ("baseline", np.asarray(14, np.int64)),
            ("ns", np.ones(53, np.int64)),
            ("peak", np.arange(90, 37, -1, dtype=np.int64)),
            ("peak", np.ones(52, np.int64)),
            ("lengths", meta["lengths"][1, 1]),
            ("profile_margin", np.full(8, np.nan, np.float32)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                run.validate({**profile, key: val}, meta, 0, "profile", width=8)
        with self.assertRaises(ValueError):
            run.validate(endpoint, meta, 0, "endpoint", width=9)
        (self.folder / "endpoint-8.npz").unlink()
        with self.assertRaises(FileNotFoundError):
            run.aggregate(self.folder, meta, width=8)

    def test_preflight_only(self):
        with (
            patch.object(run.train, "inputs", return_value=(None,) * 6) as inputs,
            patch.object(run.Sites, "load") as load,
        ):
            run.main(self.folder, self.folder, preflight=True)
            inputs.assert_called_once_with(self.folder, self.folder, run.TRAIN)
            load.assert_not_called()
        self.assertNotIn("raw", run.expected())
        self.assertNotIn("torch", run.expected())
        self.assertEqual(run.expected()["checkpoints"], [*range(52), "return"])

    def test_bundle_sources_and_training_only_manifest(self):
        modules = bundle.pack.MODULES.copy()
        root = Path(__file__).resolve().parents[1]
        (self.folder / "questions.npz").write_bytes(b"dummy")
        with patch.object(bundle.pack, "Path", side_effect=lambda p: root / p):
            bundle.build(self.folder)
        self.assertEqual(bundle.pack.MODULES, modules)
        with tarfile.open(self.folder / "code.tgz") as f:
            names = [Path(name).stem for name in f.getnames()]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), len(modules) + len(bundle.EXTRA) + 2)
        self.assertIn("rtm_repair_memodaydory_site_model", names)
        self.assertIn("rtm_repair_memodaydory_site_run", names)
        self.assertFalse(
            any(
                name.endswith(("_site_score", "_slope_prepare", "_head_toy"))
                for name in names
            )
        )
        manifest = (self.folder / "files.sha256").read_text().splitlines()
        self.assertEqual(
            [line.split()[-1] for line in manifest], ["code.tgz", "questions.npz"]
        )
