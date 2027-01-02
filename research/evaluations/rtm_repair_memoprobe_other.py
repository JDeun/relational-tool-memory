"""R7611. Four families with partially ambiguous pairs of old observations."""


def _packages():
    # A store sells kits with one or two of each part. The first two
    # quotes have equal prices for different pairs of parts.
    past, probe = (51, 51, 102), (86, 43, 43)
    return (
        (
            ("kit with one of each part", "kit with extra cable and light"),
            (
                lambda frame, cable, light: frame + cable + light,
                lambda frame, cable, light: frame + 2 * cable + 2 * light,
            ),
            past,
            probe,
            (71, 97, 59),
        ),
        (
            ("kit with extra frame", "kit with extra light"),
            (
                lambda frame, cable, light: 2 * frame + cable + light,
                lambda frame, cable, light: frame + cable + 2 * light,
            ),
            past,
            probe,
            (82, 46, 39),
        ),
        (
            ("kit with extra cable", "kit with extra frame and light"),
            (
                lambda frame, cable, light: frame + 2 * cable + light,
                lambda frame, cable, light: 2 * frame + cable + 2 * light,
            ),
            past,
            probe,
            (59, 71, 53),
        ),
        (
            ("kit with two of each part", "kit with extra frame and cable"),
            (
                lambda frame, cable, light: 2 * (frame + cable + light),
                lambda frame, cable, light: 2 * frame + 2 * cable + light,
            ),
            past,
            probe,
            (95, 56, 57),
        ),
    )


def _ballots():
    # Strict and non-strict quorums differ only at exact division.
    past, probe = (52,), (99,)
    return (
        (
            ("votes for at least half", "votes for over four ninths"),
            (lambda n: (n + 1) // 2, lambda n: 4 * n // 9 + 1),
            past,
            probe,
            (176,),
        ),
        (
            ("votes for at least four ninths", "votes for over half"),
            (lambda n: (4 * n + 8) // 9, lambda n: n // 2 + 1),
            past,
            probe,
            (182,),
        ),
        (
            ("votes for over two thirds", "votes for at least three quarters"),
            (lambda n: 2 * n // 3 + 1, lambda n: (3 * n + 3) // 4),
            past,
            probe,
            (124,),
        ),
        (
            ("votes for over three quarters", "votes for at least two thirds"),
            (lambda n: 3 * n // 4 + 1, lambda n: (2 * n + 2) // 3),
            past,
            probe,
            (129,),
        ),
    )


def _spell(letters):
    replacements = {"s": "5", "o": "0", "i": "1", "e": "3"}
    table = str.maketrans({k: replacements[k] for k in letters})
    return lambda word: word.translate(table)


def _spellings():
    past, probe = ("stone",), ("shine",)
    return (
        (
            ("digit substitution for s", "digit substitution for s o i e"),
            (_spell("s"), _spell("soie")),
            past,
            probe,
            ("noise",),
        ),
        (
            ("digit substitution for s e", "digit substitution for s o i"),
            (_spell("se"), _spell("soi")),
            past,
            probe,
            ("spice",),
        ),
        (
            ("digit substitution for s i", "digit substitution for s o e"),
            (_spell("si"), _spell("soe")),
            past,
            probe,
            ("spore",),
        ),
        (
            ("digit substitution for s i e", "digit substitution for s o"),
            (_spell("sie"), _spell("so")),
            past,
            probe,
            ("sieve",),
        ),
    )


def _tiles():
    # Convert a zero-based (column, row) to one-based coordinates on
    # a nine-by-nine board viewed from one of its eight orientations.
    past, probe = ((1, 1),), ((4, 3),)
    return (
        (
            ("board address upright", "board address half turn"),
            (lambda p: (p[0] + 1, p[1] + 1), lambda p: (9 - p[0], 9 - p[1])),
            past,
            probe,
            ((0, 2),),
        ),
        (
            ("board address clockwise", "board address counterclockwise"),
            (lambda p: (9 - p[1], p[0] + 1), lambda p: (p[1] + 1, 9 - p[0])),
            past,
            probe,
            ((2, 5),),
        ),
        (
            (
                "board address mirror left to right",
                "board address mirror top to bottom",
            ),
            (lambda p: (9 - p[0], p[1] + 1), lambda p: (p[0] + 1, 9 - p[1])),
            past,
            probe,
            ((7, 5),),
        ),
        (
            (
                "board address mirror across main diagonal",
                "board address mirror across opposite diagonal",
            ),
            (lambda p: (p[1] + 1, p[0] + 1), lambda p: (9 - p[1], 9 - p[0])),
            past,
            probe,
            ((6, 6),),
        ),
    )


def factory() -> tuple:
    """Return names, callable pair, shared past and probe, and a new query."""
    return _packages() + _ballots() + _spellings() + _tiles()
