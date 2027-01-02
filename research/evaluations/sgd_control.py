"""Standalone paired controls. No prompts or fields are drawn from test data."""

from sgd_source import Dialogue, Field, clean


def controls():
    fields = (
        Field("origin", "Place of departure", False, ()),
        Field("destination", "Place of arrival", False, ()),
    )
    places = (
        ("Mallow", "Bracken", "Silva", "Alder"),
        ("Varen", "Luson", "Mera", "Pola"),
        ("Arden", "Mallow", "Iona", "Bracken"),
        ("Doran", "Evan", "Tula", "Cirra"),
    )
    rows = []
    for left, right, goal, new in places:
        for first in (left, right):
            messages = (
                f"Start from {first} and travel to {goal}.",
                "Keep my choices.",
                f"Change the starting point to {new}.",
                "Remove the starting point.",
                f"Set the starting point to {first} again.",
            )
            turns = []
            for msg in messages:
                if turns:
                    turns.append(("SYSTEM", "Any further instructions?"))
                turns.append(("USER", msg))
            target = [
                (
                    frozenset([clean(value)]) if value else frozenset(),
                    frozenset([clean(goal)]),
                )
                for value in (first, first, new, None, first)
            ]
            rows.append((Dialogue(tuple(turns), fields), target))
    return rows
