"""Held-out reference graphs and online prefixes for new declared links."""

import itertools
import json
import sys

from rtm_lib_source import projects, vocabulary


def partitions(groups, cohort, training):
    if cohort not in ("A", "B"):
        raise ValueError("unknown cohort")
    train = groups["train" + cohort]
    for name, series in (train if training else groups["test" + cohort]).items():
        ref = {k: v for k, v in train.items() if k != name}
        if not training and name in train:
            raise ValueError("project overlap")
        yield ref, series


def transitions(series):
    prior = set()
    for t, (now, nxt) in enumerate(itertools.pairwise(series)):
        prior.update(now)
        yield t, frozenset(prior), nxt - prior


def report(groups, cohort, training):
    event_count = 0
    panels = []
    width = []
    forced = 0
    all_widths = []
    for ref, series in partitions(groups, cohort, training):
        names = vocabulary(ref)
        eligible = []
        for t, seen, fresh in transitions(series):
            valid = names - seen
            all_widths.append(len(valid))
            if not fresh:
                continue
            event_count += 1
            pos = valid & fresh
            if not pos:
                continue
            forced += int(len(valid) == len(pos))
            width.append(len(valid))
            eligible.append(t)
        panels.append(len(eligible))
    if not width or min(all_widths) < 2 or forced or sum(n >= 2 for n in panels) < 8:
        raise ArithmeticError("empty or trivial conditional trial")
    return {
        "projects": len(panels),
        "events": event_count,
        "known": len(width),
        "pairs": sum(n >= 2 for n in panels),
        "forced": forced,
        "min_unseen": min(all_widths),
        "min_candidates": min(width),
        "max_candidates": max(width),
    }


if __name__ == "__main__":
    data, _ = projects(sys.argv[1])
    print(
        json.dumps(
            {
                role + c: report(data, c, role == "train")
                for c in "AB"
                for role in ("train", "test")
            },
            sort_keys=True,
            indent=2,
        )
    )
