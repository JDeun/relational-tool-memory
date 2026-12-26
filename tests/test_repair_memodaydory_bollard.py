"""Hand cases and a full count for the public BOLLARD argument."""

import unittest

from rtm_repair_memodaydory_bollard import hits, paired, paths, simultaneous, unpaired


class BinaryProof(unittest.TestCase):
    def test_flip_and_check(self):
        self.assertEqual(paths((1, 0), 1, 1, 1), ((0, 1, True),) * 3)
        self.assertEqual(paths((1, 0), 1, 0, 1), ((0, 0, False),) * 3)

    def test_same_answer_saves_checks(self):
        rows = [(paths((1, 1), b, 1, 1), b) for b in (0, 1)]
        self.assertEqual(rows[0][0], ((1, 1, False), (1, 0, True), (0, 1, True)))
        self.assertEqual(hits(rows), [[1, 0, 2], [1, 2, 0]])

    def test_full_count(self):
        r = paired()
        self.assertEqual(r["complementaryFunctions"], 16)
        self.assertEqual(r["matchedPairs"], 8192)
        self.assertEqual(r["beforeAndAfterEqualities"], 16384)
        self.assertEqual(r["pairsWithOppositeAnswers"], 4096)
        self.assertEqual(r["rowsWithFewerRequests"], 4096)

    def test_broken_pairs(self):
        self.assertEqual(unpaired(), [[4, 2, 2], [4, 2, 2]])

    def test_source_polarity_confounded(self):
        self.assertEqual(
            simultaneous(),
            {
                "frames": 16,
                "agreeOnDifferentCommands": 4,
                "alsoFailReversalOnEqualCommands": 2,
            },
        )
