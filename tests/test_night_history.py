import random
import unittest

from night_history import History


class TestNightHistory(unittest.TestCase):
    def test_empty_and_latest_identity(self):
        history = History()
        key = ("build", 0, "main")
        self.assertEqual(history.features(1, *key, 0), [(0.5, 0, 365)] * 7)
        self.assertIsNone(history.last(1, *key, 0))
        self.assertEqual(history.status(1, *key, 0), "new")
        history.add(1, *key, 0, True)
        self.assertEqual(history.last(1, *key, 1), 1)
        self.assertIs(type(history.last(1, *key, 1)), int)
        self.assertEqual(history.status(1, *key, 1), "changed")
        history.add(1, *key, 1, False)
        self.assertEqual(history.status(1, *key, 1), "same")
        self.assertEqual(history.status(1, *key, 0), "changed")
        self.assertEqual(history.last(1, *key, 0), 0)
        self.assertIsNone(history.last(1, "build", 1, "main", 1))
        self.assertEqual(history.status(1, "build", 0, "dev", 1), "new")
        self.assertEqual(history.features(1, *key, 0)[6], (6 / 11, 1, 0))

    def test_inclusive_window_sparse_days_and_capped_ages(self):
        history = History()
        key = (1, 2, 3, "ready")
        for failed in (1, 0, 1):
            history.add(100, *key, failed)
        history.add(107, *key, 0)
        self.assertEqual(history.features(114, *key)[2], (0.5, 4, 7))
        self.assertEqual(history.features(115, *key)[2], (5 / 11, 1, 8))
        self.assertEqual(history.features(121, *key)[2], (5 / 11, 1, 14))
        self.assertEqual(history.features(122, *key)[2], (0.5, 0, 365))
        cells = history.features(900, *key)
        self.assertEqual(cells[0], (0.5, 4, 365))
        self.assertEqual(cells[1], (0.5, 4, 365))
        self.assertEqual(history.last(900, *key), 0)
        self.assertEqual(history.status(900, *key), "same")
        history.add(900, *key, 1)
        self.assertEqual(history.features(900, *key)[2][1:], (1, 0))

    def test_pooling_order_and_prior(self):
        history = History()
        for row in (
            (0, "a", 1, "r", 0, 1),
            (1, "a", 2, "r", 0, 1),
            (2, "b", 1, "r", 0, 0),
            (3, "a", 1, "s", 0, 1),
            (4, "a", 1, "r", 1, 1),
        ):
            history.add(*row)
        cells = history.features(15, "a", 1, "r", 0)
        self.assertEqual(
            [cell[1:] for cell in cells],
            [(5, 11), (2, 11), (1, 11), (3, 11), (3, 11), (4, 11), (1, 15)],
        )
        self.assertEqual(cells[0][0], 5 / 7)
        for (p, n, _), f in zip(cells[1:], (2, 1, 3, 2, 4, 1)):
            self.assertAlmostEqual(p, (f + 50 / 7) / (n + 10))

    def test_online_against_complete_history_scan(self):
        rng = random.Random(488901001)
        history = History()
        events = []
        day = 0
        for _ in range(320):
            day += rng.choice((0, 0, 1, 2, 4, 15))
            task, system, rel, state = (rng.randrange(n) for n in (3, 3, 2, 3))
            query = (day, task, system, rel, state)
            exact = [e for e in events if e[1:4] == query[1:4]]
            groups = [
                events,
                exact,
                [e for e in exact if e[0] >= day - 14],
                [e for e in events if e[1] == task and e[3] == rel],
                [e for e in events if e[2] == system and e[3] == rel],
                [e for e in events if e[1] == task],
                [e for e in exact if e[4] == state],
            ]
            cells = history.features(*query)
            self.assertEqual(len(cells), 7)
            prior = (sum(e[5] for e in events) + 1) / (len(events) + 2)
            for i, group in enumerate(groups):
                failures = sum(e[5] for e in group)
                age = min(365, day - group[-1][0]) if group else 365
                expected = (
                    prior if i == 0 else (failures + 10 * prior) / (len(group) + 10)
                )
                self.assertAlmostEqual(cells[i][0], expected)
                self.assertEqual(cells[i][1:], (len(group), age))
            self.assertEqual(history.last(*query), exact[-1][5] if exact else None)
            status = (
                "new" if not exact else "same" if exact[-1][4] == state else "changed"
            )
            self.assertEqual(history.status(*query), status)
            event = (*query, rng.randrange(2))
            history.add(*event)
            events.append(event)

    def test_invalid_order_and_nonbinary_response(self):
        history = History()
        key = (1, 1, 1, 1)
        history.features(4, *key)
        with self.assertRaises(ValueError):
            history.add(3, *key, 1)
        with self.assertRaises(ValueError):
            history.add(4, *key, 2)
        history.add(5, *key, 0)
        for method in (history.features, history.status, history.last):
            with self.assertRaises(ValueError):
                method(4, *key)
        self.assertEqual(history.features(5, *key)[0], (1 / 3, 1, 0))


if __name__ == "__main__":
    unittest.main()
