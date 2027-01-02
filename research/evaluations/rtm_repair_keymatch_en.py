EN = (
    (
        (
            (
                "Please check that shortest paths use edge weights and that the degree "
                "count gives indegree in place of total degree. Start with the path calculation."
            ),
            (
                "Please check that shortest paths use edge weights and that the degree "
                "count gives indegree in place of total degree. Start with the degree count."
            ),
        ),
        (
            (
                "Schedule the check for indegree instead of total degree after the "
                "check for edge weights in shortest path calculations."
            ),
            (
                "Schedule the check for indegree instead of total degree before the "
                "check for edge weights in shortest path calculations."
            ),
        ),
    ),
    (
        (
            (
                "Test raw HTML rendering before checking that an ordinary newline "
                "produces a hard break."
            ),
            (
                "Test raw HTML rendering after checking that an ordinary newline "
                "produces a hard break."
            ),
        ),
        (
            (
                "We need to verify that ordinary newlines become hard breaks and that "
                "raw HTML renders. Give the HTML check first priority."
            ),
            (
                "We need to verify that ordinary newlines become hard breaks and that "
                "raw HTML renders. Give the newline check first priority."
            ),
        ),
    ),
    (
        (
            (
                "Please check case-insensitive matching of allowed values and clamping "
                "of out-of-range integers. Leave the clamping check until last."
            ),
            (
                "Please check case-insensitive matching of allowed values and clamping "
                "of out-of-range integers. Leave the matching check until last."
            ),
        ),
        (
            (
                "Book the check for clamping out-of-range integers for 10 am today "
                "and the check for case-insensitive matching of allowed values for 9 am today."
            ),
            (
                "Book the check for clamping out-of-range integers for 9 am today "
                "and the check for case-insensitive matching of allowed values for 10 am today."
            ),
        ),
    ),
    (
        (
            (
                "Please verify that the field appears in repr and that it counts "
                "toward equality. Run the repr check first."
            ),
            (
                "Please verify that the field appears in repr and that it counts "
                "toward equality. Run the equality check first."
            ),
        ),
        (
            (
                "The check that the field participates in equality should follow "
                "the check that repr includes the field."
            ),
            (
                "The check that the field participates in equality should precede "
                "the check that repr includes the field."
            ),
        ),
    ),
    (
        (
            "Check line numbers this morning and inline CSS this afternoon.",
            "Check line numbers this afternoon and inline CSS this morning.",
        ),
        (
            "For the inline CSS and line number checks, start with line numbers.",
            "For the inline CSS and line number checks, start with inline CSS.",
        ),
    ),
    (
        (
            (
                "Put the test for expanding products into polynomial terms ahead of "
                "the test for returning an evaluated derivative."
            ),
            (
                "Put the test for expanding products into polynomial terms behind "
                "the test for returning an evaluated derivative."
            ),
        ),
        (
            (
                "Please check that the derivative comes back evaluated and that "
                "products expand into polynomial terms. Begin with expansion."
            ),
            (
                "Please check that the derivative comes back evaluated and that "
                "products expand into polynomial terms. Begin with the derivative."
            ),
        ),
    ),
)
