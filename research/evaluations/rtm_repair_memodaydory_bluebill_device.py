"""BLUEBILL. Paired source checks under a diagnostic intervention.

Using complementary commands reads the inspected source without exposing
the current answer. The diagnostic setting can itself change the source.
The four channels are potential reports for one underlying situation.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_tandem_device as t
from rtm_repair_memodaydory_pochard_device import (
    assign,
    contrast,
    paired,
    probes,
    record,
)

NAMES = (
    (
        ("chalk dial", "분필 다이얼"),
        ("wax latch", "밀랍 걸쇠"),
        ("oat cage", "귀리 상자"),
        ("silk frame", "비단 틀"),
        ("cork seal", "코르크 마개"),
        ("oak cap", "참나무 뚜껑"),
        ("glass lid", "유리 덮개"),
        ("iron loop", "쇠고리"),
    ),
    (
        ("sand valve", "모래 밸브"),
        ("yarn clamp", "실 고정대"),
        ("steel case", "강철 통"),
        ("wool gate", "양모 문"),
        ("lime box", "석회 상자"),
        ("bean rack", "콩 선반"),
        ("flour drum", "곡분 통"),
        ("glass door", "유리문"),
    ),
)
ENDINGS = (
    ("Keep.", "Invert.", "Lock shut.", "Lock open."),
    ("유지.", "반전.", "닫힘 고정.", "열림 고정."),
)


def command(split, ko, value, negative):
    # Positive control: identical vocabulary across different tools.
    del split
    state = (("shut", "open"), ("닫힘", "열림"))[ko][value ^ negative]
    if ko:
        return state + (" 제외." if negative else " 선택.")
    return ("Not " if negative else "Set ") + state + "."


def render(split, tool, ko, a, b, c, order, background, negative):
    site = ((("Arch", "Bay"), ("아치", "만")), (("Pier", "Port"), ("부두", "항구")))[
        split
    ][ko][background]
    ctx = site + " " + NAMES[split][tool][ko] + "."
    pair = [j + " " + command(split, ko, x, negative) for j, x in (("A", a), ("B", b))]
    return " | ".join((ctx, pair[order], pair[1 - order], ENDINGS[ko][c]))


def build(secret, train, phase):
    t._validate(secret, train, phase)
    split = 0 if train else 1
    key = hmac.digest(secret, b"bluebill/locks/v1/" + bytes([split]), "sha256")
    modes = t._modes(key)
    rates = assign(modes, t._shuffle(key, "disagreement", (1, 6, 10, 15)))
    style = t._layout(key)
    grid = tuple(product((0, 1), (0, 1), range(4)))
    index = t._shuffle(key, "requests", product(range(8), range(16), (0, 1)))
    history = t._observe(key, [t0 for t0, _, _ in index], modes)
    history["audit"] = [
        [record(key, j, m, row) for m, row in enumerate(pair)]
        for j, pair in enumerate(modes)
    ]
    history["paired"] = [
        [paired(key, j, m, count) for m, count in enumerate(pair)]
        for j, pair in enumerate(rates)
    ]
    prompts = []
    extra = None
    if phase == "train":
        extra = {"parts": [], "forced": [], "observed": []}
    if phase in ("probes", "targets"):
        extra = (
            {"signal": []}
            if phase == "probes"
            else {
                "meta": [],
                "modes": modes,
                "disagreements": rates,
                "switch": [],
                "actual": [],
                "interventions": [],
            }
        )
        switches, errors = {}, {}
        for j, pair in enumerate(modes):
            for m, (_, _, weak, _) in enumerate(pair):
                path = f"present/{j}/{m}/"
                switches[j, m] = t._mask(key, path + "switch", 6 if weak else 4)
                if phase == "probes":
                    errors[j, m] = list(
                        zip(
                            *(
                                t._mask(key, path + str(k), n)
                                for k, n in enumerate((6, rates[j][m], 2, 2))
                            ),
                            strict=True,
                        )
                    )
    for j, i, ko in index:
        a, b, c = grid[i]
        form = t._style(style, modes[j][0], a, b, c)
        prompts.append(render(split, j, ko, a, b, c, *form))
        if phase == "train":
            for name, v in zip(
                ("parts", "forced", "observed"),
                t._training(a, b, c, modes[j]),
                strict=True,
            ):
                extra[name].append(v)
        elif phase in ("probes", "targets"):
            now = [r ^ switches[j, m][i] for m, (r, *_) in enumerate(modes[j])]
            if phase == "probes":
                extra["signal"].append(
                    [probes(a, b, r, errors[j, m][i]) for m, r in enumerate(now)]
                )
            else:
                extra["meta"].append([j, a, b, c, ko, *form])
                extra["switch"].append([switches[j, m][i] for m in (0, 1)])
                trial = [
                    contrast(a, b, c, r, modes[j][m][1]) for m, r in enumerate(now)
                ]
                extra["actual"].append([y for y, _ in trial])
                extra["interventions"].append([v for _, v in trial])
    return prompts, history, extra
