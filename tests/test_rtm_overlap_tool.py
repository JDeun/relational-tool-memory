import unittest

from research.evaluations.rtm_overlap_tool import Session, catalog


class OverlapToolTests(unittest.TestCase):
    def test_all_observations_against_interval_membership(self):
        for backend in ("train", "A", "B"):
            records = catalog(backend)
            self.assertEqual(len(records), 64)
            for i, record in enumerate(records):
                with self.subTest(backend=backend, index=i):
                    states = divmod(i, 8)
                    self.assertEqual(set(record), {"hits", "labels"})
                    self.assertEqual(
                        record["hits"],
                        [int(s == j) for s in states for j in range(7)],
                    )
                    self.assertEqual(
                        record["labels"], [int(1 <= s <= 4) for s in states]
                    )
                    for x in record["hits"] + record["labels"]:
                        self.assertIs(type(x), int)

    def test_adjacent_starts_and_restoration(self):
        for backend in ("train", "A", "B"):
            with self.subTest(backend=backend):
                session = Session(backend, (4, 5))
                self.assertEqual(session.probe(4), 1)
                self.assertEqual(session.probe(12), 1)
                self.assertEqual(session.targets(), [1, 0])

    def test_detached_and_shared_center(self):
        for backend in ("train", "A", "B"):
            with self.subTest(backend=backend):
                session = Session(backend, (7, 2))
                self.assertEqual(session.probe(2), 0)
                self.assertEqual(session.probe(9), 1)
                self.assertEqual(session.targets(), [0, 1])

    def test_budget_rejections_and_finalization(self):
        for backend in ("train", "A", "B"):
            with self.subTest(backend=backend):
                session = Session(backend, (0, 0))
                for action in (-1, 14, False, 0.0, "0"):
                    with self.assertRaises(ValueError):
                        session.probe(action)
                self.assertEqual(session.probe(0), 1)
                with self.assertRaises(ValueError):
                    session.probe(0)
                self.assertEqual(session.probe(7), 1)
                with self.assertRaises(RuntimeError):
                    session.probe(6)
                self.assertEqual(session.targets(), [0, 0])
                with self.assertRaises(RuntimeError):
                    session.targets()
                early = Session(backend, (1, 3))
                self.assertEqual(early.targets(), [1, 1])
                with self.assertRaises(RuntimeError):
                    early.probe(1)
                zero = Session(backend, (6, 7), limit=0)
                with self.assertRaises(RuntimeError):
                    zero.probe(6)
                self.assertEqual(zero.targets(), [0, 0])

    def test_invalid_session(self):
        with self.assertRaises(ValueError):
            Session("C", (0, 0))
        for states in ((0,), (0, 0, 0), (-1, 0), (0, 8), (True, 0), [0, 1]):
            with self.assertRaises(ValueError):
                Session("train", states)
        for limit in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                Session("A", (0, 0), limit)
