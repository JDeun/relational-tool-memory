"""Post-hoc control. Separate empty and populated KEEP actions without refitting."""

import hashlib
import json
import lzma
from collections import Counter, defaultdict

from verify_turns import HASHES, HERE


def retention():
    out = {}
    for tag, digest in HASHES.items():
        packed = (HERE / (tag + ".json.xz")).read_bytes()
        assert hashlib.sha256(packed).hexdigest() == digest
        reports = defaultdict(Counter)
        for split in json.loads(lzma.decompress(packed))["results"].values():
            for runs in split:
                for m, row in runs.items():
                    c = reports[m]
                    previous = [0] * len(row["base"][0])
                    for state in row["base"]:
                        for old, (new, op, source) in zip(previous, state, strict=True):
                            c["populated" if old else "vacant"] += 1
                            if op == "keep":
                                assert old == new
                                c["retain" if old else "keep_blank"] += 1
                            if old and op == "write":
                                c["repeat" if new == old else "replace"] += 1
                            if old and op == "clear":
                                c["erase"] += 1
                            if not old and op == "write":
                                c["fill"] += 1
                        previous = [v for v, _, _ in state]
        out[tag] = {m: dict(c) for m, c in reports.items()}
    return out


if __name__ == "__main__":
    print(json.dumps(retention(), sort_keys=True))
