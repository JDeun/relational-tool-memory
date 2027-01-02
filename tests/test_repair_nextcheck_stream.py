"""R6703 synthetic two-direction fixtures only."""

import unittest

import numpy as np
import rtm_repair_nextcheck_stream as stream


class NextCheckStreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dist = {"mass": np.full((2, 2), 0.5)}
        cls.channels = {
            "part": np.array([[0.6, -0.2], [-0.6, 0.2]]),
            "reverse": np.array([1, 0]),
        }
        cls.z = stream.simulate(cls.dist, cls.channels)

    def test_reproducibility_and_random_budget(self):
        z = self.z
        repeated = stream.simulate(self.dist, self.channels)
        for key, array in z.items():
            np.testing.assert_array_equal(array, repeated[key])
        self.assertEqual(z["observed"].shape, (2, 32, 720, 2))
        for key in ("ticket", "offer", "coin", "random", "replace"):
            self.assertEqual(z[key].shape, (2, 32, 720))
        for key in ("rates", "clean", "damage"):
            self.assertEqual(z[key].shape, (4, 2, 32, 720, 2))
        for key in ("ticket", "coin", "random"):
            self.assertEqual(z[key].dtype, np.int8)
        np.testing.assert_array_equal(z["offer"].reshape(-1, 2).sum(-1), 1)
        np.testing.assert_array_equal((z["random"] >= 0).sum(-1), 360)
        np.testing.assert_array_equal(z["random"][z["offer"]], z["coin"][z["offer"]])
        np.testing.assert_array_equal(z["random"][~z["offer"]], -1)
        blocks = z["ticket"].reshape(-1, 48)
        np.testing.assert_array_equal(
            np.sort(blocks), np.tile(np.arange(48), (len(blocks), 1))
        )

    def test_seeded_worlds_and_shared_noise(self):
        z = self.z
        rng = np.random.default_rng(670301)
        seen, fresh = (rng.random((2, 2, 32, 720, 2)) >= 0.5).astype(int)
        np.testing.assert_array_equal(z["observed"], seen)
        noise = rng.random(seen.shape)
        keys = rng.random((2, 32, 15, 48))
        np.testing.assert_array_equal(z["ticket"], keys.argsort(-1).reshape(2, 32, 720))
        positions = rng.integers(2, size=(2, 32, 360)).repeat(2, axis=2)
        slots = positions == np.arange(720) % 2
        np.testing.assert_array_equal(z["offer"], slots)
        np.testing.assert_array_equal(z["coin"], rng.integers(2, size=slots.shape))
        for key, bounds in (
            ("onset", (150, 230)),
            ("end", (450, 530)),
            ("durations", (55, 125)),
        ):
            shape = (2, 32, 14) if key == "durations" else (2, 32)
            np.testing.assert_array_equal(
                z[key], rng.integers(bounds[0], bounds[1] + 1, size=shape)
            )
        event = noise < z["rates"]
        expected = np.broadcast_to(seen, event.shape).copy()
        expected[event] ^= 1
        redraw = event[3] & z["replace"][..., None]
        expected[3][redraw] = fresh[redraw]
        np.testing.assert_array_equal(z["clean"], expected)
        np.testing.assert_array_equal(z["damage"], expected != seen)
        self.assertTrue((redraw & ~z["damage"][3]).any())
        self.assertTrue((redraw & z["damage"][3]).any())

    def test_intervals_and_focal_reversal(self):
        z = self.z
        for g, p in np.ndindex(2, 32):
            start, end = z["onset"][g, p], z["end"][g, p]
            normal = np.ones(720, bool)
            normal[start:end] = False
            np.testing.assert_array_equal(normal, z["replace"][g, p])
            alternating = np.repeat(np.arange(14) % 2, z["durations"][g, p])[:720]
            for side in range(2):
                values = z["rates"][:, g, p, :, side ^ (p % 2)]
                np.testing.assert_array_equal(values[0], (0.035, 0.065)[side])
                np.testing.assert_array_equal(
                    values[1], 0.07 if side else np.where(normal, 0.04, 0.83)
                )
                np.testing.assert_array_equal(
                    values[2], np.where(alternating == side, 0.81, 0.05)
                )
                np.testing.assert_array_equal(values[3], (0.84, 0.09)[side])

    def test_rejects_incompatible_channels(self):
        with self.assertRaises(ValueError):
            stream.simulate({"mass": np.array([[0.3, 0.7], [0.5, 0.5]])}, self.channels)
        for update in (
            {"reverse": np.array([0, 1])},
            {"reverse": np.array([2, 0])},
            {"part": np.zeros((2, 2))},
        ):
            with self.assertRaises(ValueError):
                stream.simulate(self.dist, {**self.channels, **update})


if __name__ == "__main__":
    unittest.main()
