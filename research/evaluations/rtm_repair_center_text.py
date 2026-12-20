"""Short transfer notices for six tool families with two behaviors each."""

FRESH = (
    (
        (
            "Which tenth does the display pick for a reading of 8.65?",
            "Try the dial at minus 3.05 with room for one decimal place.",
            "Review how ties round and skip the digit count on division.",
            "Division precision is outside this check of halfway rounding.",
        ),
        (
            "How many figures does the display carry for 46 divided by 7?",
            "Count the meaningful digits when 58 litres go into seven equal tanks.",
            "Leave halfway decisions aside and inspect the precision of quotients.",
            "Check significant figures in division only, excluding the rule for rounding ties.",
        ),
    ),
    (
        (
            "Does the route planner see a lane entry for ?lane=&gate=east?",
            "List the keys in '?lot=8&bay=' that reach the garage page.",
            "Plus decoding can wait while we trace parameters with no value.",
            "Review retention of empty fields only and skip plus sign conversion.",
        ),
        (
            "What title reaches the booking desk from ?show=Jazz+Night?",
            "Inspect the character between Fox and Run after parsing '?trail=Fox+Run'.",
            "Follow the plus through decoding and leave empty parameters out.",
            "Blank field retention is unrelated to this check of plus signs in links.",
        ),
    ),
    (
        (
            "Will the filter a% pick up ALPINE in the resort list?",
            "Compare hits for Atlas and atlas under the same lowercase prefix search.",
            "Investigate capitals in wildcard searches and disregard the ordering of NULLs.",
            "Missing row placement is out of scope for this LIKE case check.",
        ),
        (
            "Sort racks numbered 9, NULL and 12 and locate the unnumbered rack.",
            "Where does an unset rank fall alongside ranks 4 and 16 in ascending order?",
            "Ignore letter case in LIKE and locate missing values in sorted output.",
            "Test NULL placement in the listing without revisiting wildcard case matching.",
        ),
    ),
    (
        (
            "How much of 'drums bass # rehearsal' reaches the instrument list?",
            "Count the words returned for 'dock # closed until noon' on staging.",
            "Punctuation inside words is a separate issue from comments beginning with a hash.",
            "Trace comment handling after # and skip the whitespace splitting review.",
        ),
        (
            "How many pieces does the scanner make of 'size=medium'?",
            "Try 'flute/trumpet duo' and inspect the boundary at the slash.",
            "Check punctuation between spaces and leave hash comments out of this run.",
            "Comment markers are outside today's test of punctuation within tokens.",
        ),
    ),
    (
        (
            "How many lines does trombone occupy in a five-column box?",
            "Fit evergreen into a strip five letters wide and inspect the break.",
            "Review breaks within oversized words without checking spaces at line endings.",
            "Skip trimming at the right margin and inspect how wide words wrap.",
        ),
        (
            "In a five-column preview of 'warm tea', what follows the m before the break?",
            "Measure the line containing sun when 'sun hat' wraps at five characters.",
            "Long word splitting is excluded from the audit of trailing blanks.",
            "Check spaces before line breaks and set aside breaks inside words.",
        ),
    ),
    (
        (
            "For batches of 6 and 4, what value opens the tally?",
            "Count the running totals emitted for a shipment of 15 crates followed by 7.",
            "Unequal list lengths are irrelevant here, so check the accumulator's starting zero.",
            "Inspect the opening zero in the tally without testing unmatched entries in a zip.",
        ),
        (
            "How many rows result when we pair Oslo and Lima with just one code?",
            "Look for the spare ticket when seats D and E meet tickets 6, 7 and 8.",
            "Track leftover items in zipped lists and disregard the initial zero in accumulation.",
            "Leave the tally's initial zero alone and check what happens to unpaired elements.",
        ),
    ),
)
