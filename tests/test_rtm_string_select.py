"""Synthetic fixtures for a literal-only BUSTLE data selection."""

import json
import unittest

from rtm_string_select import Literals, manifest, select


def listing(rows):
    items = []
    for args, value in rows:
        strings = ", ".join(json.dumps(x, ensure_ascii=False) for x in args)
        label = json.dumps(value, ensure_ascii=False)
        items.append(f"Example.create(Arrays.asList({strings}), {label})")
    return "Arrays.asList(" + ",\n".join(items) + ");"


def method(train, test, failure=False):
    tag = "BenchmarkTag.SHOULD_FAIL" if failure else "BenchmarkTag.CONSTANT"
    return f"""
  public static Benchmark secretName() {{
    List<Example> examples = {listing(train)}
    List<Example> testExamples = {listing(test)} // comment
    String name = "not evidence";
    String expectedProgram = "hidden rule";
    ImmutableList<BenchmarkTag> tags = ImmutableList.of({tag});
  }}
"""


class Select(unittest.TestCase):
    def setUp(self):
        self.train = [[["first", "a"], "x"], [["first", "b"], "y"]]
        self.test = [[[str(i), ""], str(i + 2)] for i in range(4)]

    def test_literals_and_escapes(self):
        rows = [[['quoted "value"', "x\\y", "한글"], "a\nb"]]
        literal = listing(rows).replace('"한글"', '"한"\n  + "글"')
        self.assertEqual(Literals(literal).read(), rows)

    def test_no_program_or_metadata(self):
        counts, tasks = select(method(self.train, self.test))
        self.assertEqual(counts["selected"], 1)
        self.assertEqual(tasks, [{"support": self.train, "test": self.test}])

    def test_deduplicate_keep_first_order(self):
        source = method(
            self.train + self.train[:1],
            self.test[:2] + self.train[:1] + self.test[1:],
        )
        counts, tasks = select(source + method(self.train[::-1], self.test[::-1]))
        self.assertEqual(counts["support_duplicates"], 1)
        self.assertEqual(counts["test_duplicates"], 1)
        self.assertEqual(counts["overlap"], 1)
        self.assertEqual(counts["duplicate_tasks"], 1)
        self.assertEqual(tasks, [{"support": self.train, "test": self.test}])

    def test_short_conflicting_and_failure_tasks(self):
        source = method(self.train[:1], self.test)
        source += method(self.train, self.test[:3] + self.train)
        source += method(self.train, self.test + [[self.train[0][0], "wrong"]])
        source += method(self.train, self.test, failure=True)
        counts, tasks = select(source)
        self.assertFalse(tasks)
        for key in ("conflicting_tasks", "short_support", "short_test", "should_fail"):
            self.assertEqual(counts[key], 1)

    def test_reject_nonliteral_or_unexpected_bytes(self):
        good = listing(self.train)
        for bad in (good.replace('"first"', "resolve()"), good + " run();"):
            with self.assertRaises(ValueError):
                Literals(bad).read()
        with self.assertRaisesRegex(ValueError, "digest"):
            manifest(b"wrong version")
