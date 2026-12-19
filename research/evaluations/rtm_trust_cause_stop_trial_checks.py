"""Exercise fresh transfer on the old signed archive, with no target calls."""

import unittest

import numpy as np
import rtm_trust_cause_stop_trial as trial

seal, study = trial.seal, trial.study


class Transfer(unittest.TestCase):
    def test_files(self):
        files = seal.paths()
        names = {p.name for p in files}
        self.assertEqual(len(files), len(names))
        for v in trial.panel.VERSIONS:
            self.assertNotIn(seal.target(v).name, names)
        self.assertTrue(all(f.is_file() for f in files if f.suffix == ".py"))
        self.assertIn("rtm_trust_cause_stop_trial.py", names)
        self.assertEqual(seal.sha(seal.reader.fit.PATH), seal.reader.WEIGHTS)

    def test_controls(self):
        original = seal.reader.early.read()
        with np.load(seal.reader.fit.PATH, allow_pickle=False) as f:
            choices = seal.reader.choices(original, trial.torch.from_numpy(f["offset"]))
            np.testing.assert_array_equal(choices[4:], f["chosen"])
        old = study.load(seal.reader.fit.LOCK)
        np.testing.assert_array_equal(choices[:4], np.stack(list(old.values())))

    def test_generators(self):
        self.assertEqual(trial.panel.VERSIONS, tuple(range(1735, 1743)))
        for v in trial.panel.VERSIONS:
            with trial.fresh.active(v):
                trial.provider.select_fixture(795)
                for i in range(8):
                    self.assertEqual(
                        sum(
                            trial.provider.faulty_channel(s, i)
                            for s in trial.provider.SPLITS
                        ),
                        1,
                    )
                    for split in trial.provider.SPLITS:
                        a, b, _ = trial.provider.excursion(
                            trial.provider.domain(split), i
                        )
                        if v < 1739:
                            self.assertTrue(4 <= a <= 36 and 8 <= b - a <= 20)
                        else:
                            self.assertTrue(
                                (2 <= a <= 7 or 38 <= a <= 43) and 5 <= b - a <= 15
                            )
