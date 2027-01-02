"""Manual answer key for 32 text calls, without evaluating displayed code."""

import unittest

from rtm_repair_apibind_text import entries

_EXPECTED = (
    (
        "builtins.str.lower('RedFox')",
        "builtins.str.upper('RedFox')",
        "redfox",
        "REDFOX",
    ),
    (
        "builtins.str.title('sun-lit lake')",
        "string.capwords('sun-lit lake')",
        "Sun-Lit Lake",
        "Sun-lit Lake",
    ),
    (
        "builtins.str.swapcase('SiLvEr')",
        "builtins.str.capitalize('SiLvEr')",
        "sIlVeR",
        "Silver",
    ),
    (
        "builtins.str.ljust('oak', 7, '.')",
        "builtins.str.center('oak', 7, '.')",
        "oak....",
        "..oak..",
    ),
    (
        "builtins.str.zfill('-tag', 6)",
        "builtins.str.rjust('-tag', 6, '0')",
        "-00tag",
        "00-tag",
    ),
    (
        "builtins.str.removeprefix('go-hop-go', 'go-')",
        "builtins.str.removesuffix('go-hop-go', '-go')",
        "hop-go",
        "go-hop",
    ),
    (
        "builtins.str.rstrip('xymintxy', 'xy')",
        "builtins.str.strip('xymintxy', 'xy')",
        "xymint",
        "mint",
    ),
    (
        "builtins.str.join('-', 'sun')",
        "builtins.str.replace('sun', '', '-')",
        "s-u-n",
        "-s-u-n-",
    ),
    (
        "re.sub('a+', 'X', 'baabaa')",
        "builtins.str.replace('baabaa', 'a', 'X')",
        "bXbX",
        "bXXbXX",
    ),
    (
        "urllib.parse.quote('red fox')",
        "urllib.parse.quote_plus('red fox')",
        "red%20fox",
        "red+fox",
    ),
    ("html.escape('a&amp;b')", "html.unescape('a&amp;b')", "a&amp;amp;b", "a&b"),
    (
        "posixpath.dirname('docs/img/logo')",
        "posixpath.basename('docs/img/logo')",
        "docs/img",
        "logo",
    ),
    ("ntpath.normpath('a/./b')", "posixpath.normpath('a/./b')", r"a\b", "a/b"),
    ("textwrap.dedent('  hill')", "textwrap.indent('  hill', '>')", "hill", ">  hill"),
    ("base64.b32encode(b'cat')", "base64.b64encode(b'cat')", b"MNQXI===", b"Y2F0"),
    (
        "builtins.str.format('$x{x}', x='go')",
        "string.Template('$x{x}').substitute(x='go')",
        "$xgo",
        "go{x}",
    ),
)


class TextCalls(unittest.TestCase):
    def test_all_calls_and_manual_answers(self):
        for actual, (first, second, a, b) in zip(entries(), _EXPECTED, strict=True):
            with self.subTest(first=first, second=second):
                self.assertIs(type(a), type(b))
                self.assertNotEqual(a, b)
                self.assertEqual(actual, (first, second, repr(a), repr(b)))

    def test_literal_contract_and_stability(self):
        items = entries()
        self.assertIsInstance(items, tuple)
        self.assertEqual(len(items), 16)
        self.assertEqual(entries(), items)
        calls = set()
        answers = set()
        for row in items:
            self.assertIsInstance(row, tuple)
            self.assertEqual(len(row), 4)
            for text, limit in zip(row, (45, 45, 18, 18), strict=True):
                self.assertIsInstance(text, str)
                self.assertTrue(0 < len(text) <= limit)
                self.assertTrue(text.isascii() and text.isprintable())
                self.assertEqual(text.strip(), text)
            calls.update(row[:2])
            answers.update(row[2:])
        self.assertEqual(len(calls), 32)
        self.assertEqual(len(answers), 32)
