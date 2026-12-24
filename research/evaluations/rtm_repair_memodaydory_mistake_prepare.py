"""Package two disjoint text panels locally. Do not export keys to the worker."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

TRAIN = 976901
TEST = 976902


def design(seed):
    rng = np.random.default_rng(seed)
    return rng.permutation(8), rng.permutation(32).reshape(8, 4)


def materialize(rows, seed):
    if rows.shape != (8, 2, 6) or rows.dtype.kind != "U" or np.unique(rows).size != 96:
        raise ValueError("Require eight distinct bilingual contexts")
    codes, layout = design(seed)
    text = []
    for slot in layout.ravel():
        ctx, rem = divmod(int(slot), 4)
        question, language = divmod(rem, 2)
        q0, q1, yy, yn, ny, nn = rows[ctx, language]
        # Only one report property changes. The same A and B apply to both questions.
        code = int(codes[ctx])
        pair = [(yn, nn), (yy, ny), (ny, nn), (yy, yn)][code // 2]
        if code % 2:
            pair = pair[::-1]
        text.append(((q0, q1)[question], *pair))
    return np.asarray(text)


def targets(seed):
    codes, layout = design(seed)
    c = codes[layout // 4]
    conflict = layout // 2 % 2 == c // 4
    yes = np.where(
        conflict[..., None],
        np.arange(2) == c[..., None] % 2,
        c[..., None] // 2 % 2 == 1,
    )
    return yes, conflict, layout % 2 == 0


def prepare(folder):
    from rtm_repair_memodaydory_mistake_cases import ROWS as evaluation
    from rtm_repair_memodaydory_mistake_train import ROWS as training

    a, b = np.asarray(training), np.asarray(evaluation)
    if np.intersect1d(a, b).size:
        raise ValueError("Reused language item across splits")
    for name, rows, seed in (("training-text", a, TRAIN), ("questions", b, TEST)):
        path = folder / (name + ".npz")
        with path.open("xb") as f:
            np.savez(f, text=materialize(rows, seed))
        print(name, io.sha(path))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
