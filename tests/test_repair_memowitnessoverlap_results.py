"""R8020–8022. Check pinned formula sources, exclusions and recheck contrasts."""

import ast
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import rtm_repair_memowitnessoverlap_index as index
from rtm_prefix_locks import PINS
from rtm_regex_alert import ROOT
from test_repair_memofield_results import get
from test_repair_memofixedmix_results import same


def formulas(path):
    # Read lambdas in textual order, independent of the pairs() tuple parser.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = (n for n in ast.walk(tree) if isinstance(n, ast.Lambda))
    for node in sorted(nodes, key=lambda n: (n.lineno, n.col_offset)):
        args = node.args.args
        names = {arg.arg: f"pos_{i}" for i, arg in enumerate(args)}
        if node.args.vararg:
            names[node.args.vararg.arg] = "rest"
        for ref in ast.walk(node.body):
            if isinstance(ref, ast.Name) and ref.id in names:
                ref.id = names[ref.id]
        yield len(args), bool(node.args.vararg), ast.unparse(node.body)


class FormulaResults(unittest.TestCase):
    def test_sources_and_exclusions(self):
        x = get(8020)
        path = next(ROOT.glob("rtm-autoresearch-8020-prefix-repair-*.json"))
        meta = json.loads(path.read_text())
        runs = (7804, 7822, 7840, 7858, 7882, 7900, 7930, 7966, 7981, 8002)
        self.assertEqual(meta["sources"], [PINS[n] for n in runs])
        here = Path(index.__file__)
        paths = [here]
        panels = {}
        for n in runs:
            panels[n] = []
            for name in index.SOURCES[n]:
                paths.append(here.with_name(name))
                half = list(formulas(paths[-1]))
                self.assertEqual(len(half), 64)
                panels[n].extend(half)
        digest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        self.assertEqual(len(digest), 21)
        self.assertEqual(meta["files"], digest)

        held = panels.pop(8002)
        known = set().union(*panels.values())
        keep = [np.ones(64, bool)]
        for key, pool in (("train", set(panels[7822])), ("prior", known)):
            matches = np.array([expr in pool for expr in held]).reshape(64, 2)
            self.assertEqual(x[key].dtype, np.bool_)
            np.testing.assert_array_equal(x[key], matches)
            keep.append(~(matches[:, 0] | matches[:, 1]))
        self.assertEqual(x["keep"].dtype, np.bool_)
        np.testing.assert_array_equal(x["keep"], keep)
        np.testing.assert_array_equal(x["count"], np.sum(keep, axis=1))
        fields = [len(set(np.flatnonzero(mask) // 4)) for mask in keep]
        np.testing.assert_array_equal(x["fields"], fields)
        np.testing.assert_array_equal(x["count"], [64, 50, 21])
        self.assertEqual(fields, [16, 16, 13])

    def test_tool_means_and_criteria(self):
        original, x, y, replay = map(get, (8015, 8020, 8021, 8022))
        tools = replay["tools"]
        self.assertEqual(tools.shape, (2, 64, 8, 6))
        self.assertTrue(((tools >= 0) & (tools <= 1)).all())
        same(y["tools"], tools)
        # R8015 grouped four tools per field and retained the fresh-rate axis.
        same(tools.reshape(2, 16, 4, 8, 6).mean(2), original["groups"].mean(2))
        same(tools.mean(1), original["summary"])
        self.assertEqual(y["meets"].dtype, np.bool_)
        for i, mask in enumerate(x["keep"]):
            scores = tools[:, mask].mean(1)
            same(y["summary"][:, i], scores)
            same(replay["summary"][:, i], scores)
            primary = scores[:, 0, 0]
            always = primary - scores[:, 0, 2]
            random = primary - scores[:, 0, 1]
            controls = primary[:, None] - scores[:, 1:7, 0]
            same(y["diff"][:, i], np.column_stack((always, random, controls.min(1))))
            passed = np.column_stack(
                (
                    always >= -0.002 - 1e-12,
                    random >= 0.005 - 1e-12,
                    (controls >= 0.02 - 1e-12).all(1),
                )
            )
            np.testing.assert_array_equal(y["meets"][:, i], passed)
