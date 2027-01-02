"""R6693/94 audit of fixed observation times and pre-purchase evidence."""

import unittest

import numpy as np
import rtm_repair_retime_evidence as evidence
import rtm_repair_retime_stream as stream
from rtm_repair_retrust_verify import forecast


def load(n, label):
    path = stream.io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json"
    return stream.io.load(path, stream.PINS[n])


class RetimeDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.channels = load(6412, "reweight-channel")
        cls.dist = load(6441, "source-mass")
        cls.setting = load(6687, "retrust-select")["setting"]
        cls.z = load(6693, "retime-stream")
        cls.e = load(6694, "retime-evidence")

    def test_archived_inputs_and_shapes(self):
        shapes = {
            "selected": (4, 2, 32, 720),
            "reply": (4, 2, 32, 720),
            "clean": (4, 2, 32, 720, 2),
            "damage": (4, 2, 32, 720, 2),
            "ticket": (2, 32, 720),
            "observed": (2, 32, 720, 2),
            "replace": (720,),
        }
        rebuilt = stream.stream(self.dist, self.channels)
        self.assertEqual(set(self.z), set(shapes))
        for k, shape in shapes.items():
            self.assertEqual(self.z[k].shape, shape, k)
            np.testing.assert_array_equal(self.z[k], rebuilt[k])
        self.assertEqual(set(self.e), {"time", "belief", "history"})
        self.assertEqual(self.e["time"].shape, (2, 32, 48))
        self.assertEqual(self.e["belief"].shape, (2, 4, 2, 32, 48, 2))
        self.assertEqual(self.e["history"].shape, (2, 48, 4, 2, 32, 2, 2))
        np.testing.assert_array_equal(self.setting, [0.5, 1.5, 96])
        _, replay = evidence.report()
        for k in self.e:
            np.testing.assert_allclose(self.e[k], replay[k], atol=1e-13, rtol=0)

    def test_seed_and_world_alignment_including_independent_substitution(self):
        z = self.z
        rng = np.random.default_rng(669301)
        draws = np.empty((2, 2, 32, 720, 2), int)
        for i, g in np.ndindex(2, 2):
            p = self.dist["mass"][g]
            cdf = np.cumsum(p / p.sum())
            draws[i, g] = np.searchsorted(
                cdf / cdf[-1], rng.random((32, 720, 2)), side="right"
            )
        seen, fresh = draws
        np.testing.assert_array_equal(z["observed"], seen)
        noise = rng.random(seen.shape)
        time = np.arange(720)
        replacement = (time < 209) | (time > 504)
        np.testing.assert_array_equal(z["replace"], replacement)
        schedules = stream.rates()
        for path, source in np.ndindex(32, 2):
            main = source == path % 2
            rates = (
                np.full(720, 0.05 if main else 0.03),
                np.where((time >= 183) & (time <= 458), 0.79, 0.05)
                if main
                else np.full(720, 0.09),
                np.where(time % 146 < 73, 0.76, 0.09)
                if main
                else np.where(time % 146 < 73, 0.09, 0.76),
                np.full(720, 0.83 if main else 0.06),
            )
            current = seen[:, path, :, source]
            opposite = self.channels["reverse"][current]
            for world, rate in enumerate(rates):
                np.testing.assert_array_equal(schedules[world, path, :, source], rate)
                altered = opposite
                if world == 3:
                    altered = np.where(replacement, fresh[:, path, :, source], opposite)
                event = noise[:, path, :, source] < rate
                np.testing.assert_array_equal(
                    z["clean"][world, :, path, :, source],
                    np.where(event, altered, current),
                )
        tickets = rng.random((2, 32, 15, 48)).argsort(-1).reshape(2, 32, 720)
        np.testing.assert_array_equal(z["ticket"], tickets)
        draw = rng.integers(2, size=(2, 32, 360))
        paid = time % 2 == np.repeat(draw, 2, axis=-1)
        source = rng.integers(2, size=tickets.shape)
        selected = np.where(paid, source, -1)
        np.testing.assert_array_equal(z["selected"], np.stack([selected] * 4))
        np.testing.assert_array_equal(paid.reshape(2, 32, 360, 2).sum(-1), 1)
        sign = np.sign(self.channels["part"].sum(-1))
        damage = sign[z["clean"]] != sign[seen]
        np.testing.assert_array_equal(z["damage"], damage)
        reply = np.where(source == 0, damage[..., 0], damage[..., 1])
        np.testing.assert_array_equal(z["reply"], np.where(paid, reply, -1))
        # A newly drawn record can still point in the old direction.
        different = z["clean"][3] != seen
        self.assertTrue((different & ~damage[3] & replacement[:, None]).any())

    def test_lottery_and_full_history_replay(self):
        z, e = self.z, self.e
        rng = np.random.default_rng(669302)
        before = forecast(z["selected"], z["reply"], self.setting)[:2]
        for index, setting in enumerate(((1, 3, 96), self.setting)):
            pathwise = evidence.search.forecast(z["selected"], z["reply"], setting)
            np.testing.assert_allclose(pathwise, before[index], atol=1e-13, rtol=0)
        for g, path in np.ndindex(2, 32):
            schedule = z["ticket"][g, path]
            np.testing.assert_array_equal(
                np.sort(schedule.reshape(15, 48), axis=1),
                np.tile(np.arange(48), (15, 1)),
            )
            times = [
                np.flatnonzero(schedule == ticket)[rng.integers(15)]
                for ticket in range(48)
            ]
            np.testing.assert_array_equal(e["time"][g, path], times)
            np.testing.assert_array_equal(schedule[times], np.arange(48))
            reference = before[:, :, g, path][:, :, times]
            np.testing.assert_allclose(
                e["belief"][:, :, g, path], reference, atol=1e-13, rtol=0
            )
            raw = self.channels["part"][z["observed"][g, path, times]]
            weight = 1 - 2 * reference
            expected = weight[..., None] * raw
            actual = e["history"][:, :, :, g, path].swapaxes(1, 2)
            np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)
            # Check both channels and the final signed contribution after reversal.
            switched = reference > 0.5 + 1e-12
            products = actual.sum(-1) * raw.sum(-1)
            self.assertTrue((products[switched] < 0).all())
        self.assertTrue((before > 0.5).any())
        self.assertTrue((before < 0.5).any())

    def test_current_and_future_replies_do_not_inform_current_weight(self):
        z, e = self.z, self.e
        reply = z["reply"].copy()
        stop = np.empty((2, 32), int)
        for g, path in np.ndindex(2, 32):
            times = e["time"][g, path]
            paid_times = times[z["selected"][0, g, path, times] >= 0]
            self.assertGreater(len(paid_times), 0)
            now = stop[g, path] = np.sort(paid_times)[len(paid_times) // 2]
            suffix = reply[:, g, path, now:]
            suffix[suffix >= 0] ^= 1
        changed = evidence.observed(
            z["selected"],
            reply,
            z["ticket"],
            z["observed"],
            self.channels["part"],
            self.setting,
        )
        np.testing.assert_array_equal(changed["time"], e["time"])
        before = e["time"] <= stop[..., None]
        self.assertEqual(np.count_nonzero(e["time"] == stop[..., None]), 64)
        for key in ("belief", "history"):
            x, y = changed[key], e[key]
            if key == "history":
                x, y = (np.moveaxis(u, 1, 4) for u in (x, y))
            np.testing.assert_array_equal(x[:, :, before], y[:, :, before])
            self.assertTrue((x[:, :, ~before] != y[:, :, ~before]).any())

    def test_invalid_lottery_shape(self):
        for ticket in (self.z["ticket"][..., :-1], self.z["ticket"].astype(float)):
            with self.assertRaises(ValueError):
                evidence.sample(ticket)


if __name__ == "__main__":
    unittest.main()
