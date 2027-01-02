import unittest
from configparser import ConfigParser
from unittest.mock import patch

import numpy as np
from field_parser import Service


class TestService(unittest.TestCase):
    def setUp(self):
        self.links = np.array([[2, 0, 1], [1, 1, 0], [2, 0, 1]])
        self.names = [[f"row{i}_{j}" for j in range(3)] for i in range(4)]
        self.service = Service(self.links, self.names)

    def test_nested_delivery_preserves_target_order(self):
        self.links.fill(0)
        self.names[1][0] = "changed"
        targets = [(3, 1), (3, 0), (0, 2), (1, 2), (3, 1)]
        np.testing.assert_array_equal(
            self.service.deliver([1, 0, 0], iter(targets)), [1, 0, 0, 0, 1]
        )
        np.testing.assert_array_equal(
            self.service.deliver([0, 1, 1], targets), [0, 1, 1, 1, 0]
        )
        self.assertEqual(self.service.deliver([0, 0, 0], []).shape, (0,))

    def test_local_intervention_and_restoration(self):
        for level, parents in enumerate(self.links, start=1):
            for i in range(3):
                bits = np.arange(3) == i
                np.testing.assert_array_equal(
                    self.service.calibrate(level, bits), bits[parents]
                )
                for j, source in enumerate(parents):
                    value = self.service.probe(level, j, i)
                    self.assertIs(type(value), int)
                    self.assertEqual(value, int(i == source))
        np.testing.assert_array_equal(
            self.service.deliver([1, 0, 0], [(3, 0), (3, 1), (3, 2)]), [0, 1, 1]
        )

    def test_exception_after_partial_output_preserves_references(self):
        original = ConfigParser.get
        reads = []

        def fail_second(parser, section, option, **kwargs):
            if not kwargs.get("raw", False):
                reads.append(section)
                if len(reads) == 2:
                    raise RuntimeError("injected read failure")
            return original(parser, section, option, **kwargs)

        with (
            patch.object(ConfigParser, "get", fail_second),
            self.assertRaisesRegex(RuntimeError, "injected read failure"),
        ):
            self.service.calibrate(2, [0, 0, 0])
        self.assertEqual(reads, self.names[2][:2])
        np.testing.assert_array_equal(
            self.service.deliver([0, 0, 1], [(3, 0), (3, 1)]), [1, 0]
        )

    def test_depth_and_fanout(self):
        links = np.array([[1, 0]] * 7)
        names = [[f"x{i}", f"y{i}"] for i in range(8)]
        env = Service(links, names)
        np.testing.assert_array_equal(env.deliver([0, 1], [(7, 0), (7, 1)]), [1, 0])
        with self.assertRaises(ValueError):
            Service([[0]] * 8, [[f"a{i}"] for i in range(9)])

    def test_bad_identifiers_and_shape(self):
        for invalid in ("a", "B", "0a", "bad:x", "bad]", "a\n", "", 2):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Service([[0]], [["a"], [invalid]])
        with self.assertRaises(ValueError):
            Service([[0]], [["a"]])
        for links in ([[1]], [[-1]], [[0.0]], [[False]], [[]], [0]):
            with self.subTest(links=links), self.assertRaises(ValueError):
                Service(links, [["a"], ["b"]])

    def test_bad_inputs(self):
        for values in ([1, 1], [0, -1, 0], [1, 2, 0], [1.0, 0.0, 0.0], [[0, 1, 0]]):
            with self.assertRaises(ValueError):
                self.service.calibrate(2, values)
        for args in ((0, 1, 0), (4, 0, 0), (2, -1, 2), (2, 2, 3)):
            with self.assertRaises(ValueError):
                self.service.probe(*args)
        with self.assertRaises(TypeError):
            self.service.probe(True, 1, 0)
        with self.assertRaises(ValueError):
            self.service.deliver([0, 0, 0], [(-1, 0)])
