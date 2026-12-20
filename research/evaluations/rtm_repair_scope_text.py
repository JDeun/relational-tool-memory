"""Matched tickets that change the scope while preserving the order of behaviors."""

PAIRS = (
    (
        (
            "For the meter display, review rounding at exact midpoints and defer the digit limit on division.",
            "For the meter display, defer rounding at exact midpoints and review the digit limit on division.",
        ),
        (
            "The audit excludes quotient precision but covers how decimal ties are rounded.",
            "The audit covers quotient precision but excludes how decimal ties are rounded.",
        ),
        (
            "How halfway readings round is in scope while significant digits in division can wait.",
            "How halfway readings round can wait while significant digits in division are in scope.",
        ),
        (
            "Leave the precision of division results aside and focus on the rule for rounding ties.",
            "Focus on the precision of division results and leave the rule for rounding ties aside.",
        ),
    ),
    (
        (
            "Skip plus sign decoding and test retention of empty query fields on the booking page.",
            "Test plus sign decoding and skip retention of empty query fields on the booking page.",
        ),
        (
            "Whether blank parameters survive parsing matters here but whether a plus becomes a space does not.",
            "Whether blank parameters survive parsing does not matter here but whether a plus becomes a space does.",
        ),
        (
            "The link migration review leaves out conversion of plus signs and includes retention of keys with empty values.",
            "The link migration review includes conversion of plus signs and leaves out retention of keys with empty values.",
        ),
        (
            "Investigate how the parser handles empty fields and postpone the check on decoding plus characters.",
            "Postpone the check on how the parser handles empty fields and investigate decoding plus characters.",
        ),
    ),
    (
        (
            "Prioritize letter case in wildcard searches and defer NULL placement in sorted results.",
            "Defer letter case in wildcard searches and prioritize NULL placement in sorted results.",
        ),
        (
            "Where unrated films sort can wait while case sensitivity in LIKE needs attention.",
            "Where unrated films sort needs attention while case sensitivity in LIKE can wait.",
        ),
        (
            "The database checklist omits the position of NULL values under sorting but includes case matching in LIKE.",
            "The database checklist includes the position of NULL values under sorting but omits case matching in LIKE.",
        ),
        (
            "Check uppercase matches for a lowercase pattern and leave ordering of missing ranks alone.",
            "Leave uppercase matches for a lowercase pattern alone and check ordering of missing ranks.",
        ),
    ),
    (
        (
            "In the command reader, ignore punctuation inside space delimited tokens and inspect comments introduced by a hash.",
            "In the command reader, inspect punctuation inside space delimited tokens and ignore comments introduced by a hash.",
        ),
        (
            "The lexer audit covers whether hash marks start comments and excludes splitting words at punctuation.",
            "The lexer audit excludes whether hash marks start comments and covers splitting words at punctuation.",
        ),
        (
            "Review what follows a hash sign but skip whether commas stay inside tokens.",
            "Skip what follows a hash sign but review whether commas stay inside tokens.",
        ),
        (
            "Token boundaries around punctuation belong in a later review and hash comment handling belongs in this one.",
            "Token boundaries around punctuation belong in this review and hash comment handling belongs in a later one.",
        ),
    ),
    (
        (
            "On narrow labels, leave trailing spaces unexamined and check breaks inside oversized words.",
            "On narrow labels, check trailing spaces and leave breaks inside oversized words unexamined.",
        ),
        (
            "Splitting words wider than the column is the issue here and trimming final spaces is outside scope.",
            "Splitting words wider than the column is outside scope and trimming final spaces is the issue here.",
        ),
        (
            "Include long word breaks in the layout audit but exclude blanks at the right margin.",
            "Exclude long word breaks from the layout audit but include blanks at the right margin.",
        ),
        (
            "Pass over whitespace before a line break and look into wrapping within a long word.",
            "Look into whitespace before a line break and pass over wrapping within a long word.",
        ),
    ),
    (
        (
            "Probe the opening zero in the running total and set aside unmatched items from paired lists.",
            "Set aside the opening zero in the running total and probe unmatched items from paired lists.",
        ),
        (
            "Keeping surplus entries when zipping lists is excluded from this review but a zero before accumulation is included.",
            "Keeping surplus entries when zipping lists is included in this review but a zero before accumulation is excluded.",
        ),
        (
            "For the stock tally, examine whether totals begin at zero and skip what happens when pairing uneven lists.",
            "For the stock tally, skip whether totals begin at zero and examine what happens when pairing uneven lists.",
        ),
        (
            "The ticket defers the fate of unpaired elements and addresses the initial zero in cumulative sums.",
            "The ticket addresses the fate of unpaired elements and defers the initial zero in cumulative sums.",
        ),
    ),
)
