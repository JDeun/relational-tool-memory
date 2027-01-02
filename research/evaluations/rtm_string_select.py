"""Read only BUSTLE example literals, never compile or run the source."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

REVISION = "d08baa7f6b2fb608a3c121535e372dceb20ae5c7"
SHA256 = "248dd00ea5b5658b4a191bed26e0d33242404060c48d7cf04faef24576f3d26f"
REPO = "https://github.com/google-research/google-research/blob/" + REVISION
METHOD = re.compile(
    r"^  public static Benchmark \w+\(\) \{(.*?)^  \}", re.MULTILINE | re.DOTALL
)
STRING = re.compile(r'"(?:[^"\\\r\n]|\\["\\bfnrt])*"')


class Literals:
    """Restricted reader for literal lists and Java string concatenation."""

    def __init__(self, text):
        self.text = text
        self.index = 0

    def space(self):
        while self.index < len(self.text) and self.text[self.index].isspace():
            self.index += 1

    def accept(self, token):
        self.space()
        if self.text.startswith(token, self.index):
            self.index += len(token)
            return True
        return False

    def expect(self, token):
        if not self.accept(token):
            raise ValueError("Unexpected syntax in example list")

    def string(self):
        parts = []
        while True:
            self.space()
            literal = STRING.match(self.text, self.index)
            if literal is None:
                raise ValueError("Only string literals are supported")
            parts.append(json.loads(literal.group()))
            self.index = literal.end()
            if not self.accept("+"):
                return "".join(parts)

    def array(self, read):
        self.expect("Arrays.asList")
        self.expect("(")
        values = [read()]
        while self.accept(","):
            values.append(read())
        self.expect(")")
        return values

    def example(self):
        self.expect("Example.create")
        self.expect("(")
        inputs = self.array(self.string)
        self.expect(",")
        output = self.string()
        self.expect(")")
        return [inputs, output]

    def read(self):
        items = self.array(self.example)
        self.expect(";")
        if not re.fullmatch(r"\s*(?://[^\r\n]*)?\s*", self.text[self.index :]):
            raise ValueError("Unexpected statement after example list")
        return items


def parse(body):
    _, examples = body.split("List<Example> examples =")
    train, tail = examples.split("List<Example> testExamples =")
    test, _ = tail.split("String name =", 1)
    return Literals(train).read(), Literals(test).read()


def select(source):
    counts = Counter()
    tasks = []
    signatures = set()
    for body in METHOD.findall(source):
        counts["methods"] += 1
        if "BenchmarkTag.SHOULD_FAIL" in body:
            counts["should_fail"] += 1
            continue
        raw = parse(body)
        seen = {}
        task = {"support": [], "test": []}
        conflict = False
        for group, items in zip(task, raw, strict=True):
            for inputs, output in items:
                key = tuple(inputs)
                if key in seen:
                    earlier, label = seen[key]
                    if label != output:
                        conflict = True
                    elif earlier == group:
                        counts[group + "_duplicates"] += 1
                    else:
                        counts["overlap"] += 1
                else:
                    seen[key] = group, output
                    task[group].append([inputs, output])
        if conflict:
            counts["conflicting_tasks"] += 1
            continue
        if len(task["support"]) < 2:
            counts["short_support"] += 1
            continue
        if len(task["test"]) < 4:
            counts["short_test"] += 1
            continue
        signature = frozenset((k, v[1]) for k, v in seen.items())
        if signature in signatures:
            counts["duplicate_tasks"] += 1
            continue
        signatures.add(signature)
        tasks.append(task)
        counts["support_rows"] += len(task["support"])
        counts["test_rows"] += len(task["test"])
    counts["selected"] = len(tasks)
    return dict(counts), tasks


def manifest(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected BUSTLE source digest")
    counts, tasks = select(data.decode("utf-8"))
    if counts["methods"] != 62 or counts["selected"] != 54:
        raise ValueError("Unexpected BUSTLE selection")
    return {
        "attribution": "BUSTLE, Augustus Odena, Kensen Shi, David Bieber, Rishabh Singh, Charles Sutton and Hanjun Dai, ICLR 2021. Google Research.",
        "paper": "https://openreview.net/forum?id=yHeg4PbFHh",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "license_statement": REPO + "/README.md#L5-L10",
        "source": REPO + "/bustle/com/googleresearch/bustle/Benchmarks.java",
        "revision": REVISION,
        "sha256": SHA256,
        "transformations": [
            "Extract only examples and testExamples as support and test, in source order.",
            "Exclude SHOULD_FAIL, conflicting and repeated tasks. Keep first occurrences of inputs, with support taking precedence.",
            "Require at least two distinct support and four separate test inputs. Omit names, descriptions, tags and programs.",
        ],
        "counts": counts,
        "tasks": tasks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            manifest(args.source.read_bytes()), ensure_ascii=False, sort_keys=True
        )
    )
