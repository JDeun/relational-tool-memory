EN = (
    (
        (
            (
                "The release checklist covers edge weights in shortest path calculations "
                "and the use of indegree in place of total degree. Hold off on the "
                "indegree check until someone signs off on the path check."
            ),
            (
                "The release checklist covers edge weights in shortest path calculations "
                "and the use of indegree in place of total degree. Hold off on the "
                "path check until someone signs off on the indegree check."
            ),
        ),
        (
            (
                "This week we are testing the switch from total degree to indegree "
                "on Thursday and the use of edge weights in shortest paths on Tuesday. "
                "Please stick to those dates."
            ),
            (
                "This week we are testing the switch from total degree to indegree "
                "on Tuesday and the use of edge weights in shortest paths on Thursday. "
                "Please stick to those dates."
            ),
        ),
    ),
    (
        (
            (
                "During the demo, verify raw HTML rendering in the opening segment "
                "and conversion of ordinary newlines to hard breaks in the closing segment."
            ),
            (
                "During the demo, verify raw HTML rendering in the closing segment "
                "and conversion of ordinary newlines to hard breaks in the opening segment."
            ),
        ),
        (
            (
                "Mark the test for turning an ordinary newline into a hard break as "
                "routine and the raw HTML rendering test as urgent. Run urgent tests first."
            ),
            (
                "Mark the test for turning an ordinary newline into a hard break as "
                "urgent and the raw HTML rendering test as routine. Run urgent tests first."
            ),
        ),
    ),
    (
        (
            (
                "Before the shift handoff, verify that allowed values match "
                "regardless of case. After the handoff, "
                "verify that out-of-range integers are clamped."
            ),
            (
                "After the shift handoff, verify that allowed values match "
                "regardless of case. Before the handoff, "
                "verify that out-of-range integers are clamped."
            ),
        ),
        (
            (
                "We can only run one test at a time. Of the tests for clamping "
                "out-of-range integers and matching allowed values regardless of case, "
                "move the matching test to the front of the queue."
            ),
            (
                "We can only run one test at a time. Of the tests for clamping "
                "out-of-range integers and matching allowed values regardless of case, "
                "move the clamping test to the front of the queue."
            ),
        ),
    ),
    (
        (
            (
                "Verifying that the field appears in repr is a prerequisite for "
                "checking that the field affects equality."
            ),
            (
                "Verifying that the field appears in repr must wait until we finish "
                "checking that the field affects equality."
            ),
        ),
        (
            (
                "At noon today, check that equality takes the field into account. "
                "At half past eleven this morning, check that repr includes the field."
            ),
            (
                "At half past eleven this morning, check that equality takes the "
                "field into account. At noon today, check that repr includes the field."
            ),
        ),
    ),
    (
        (
            (
                "Line numbers and inline CSS both need a visual check. Once you have "
                "verified the line numbers, move on to inline CSS."
            ),
            (
                "Line numbers and inline CSS both need a visual check. Once you have "
                "verified the inline CSS, move on to line numbers."
            ),
        ),
        (
            (
                "I can stay for only part of the review of inline CSS and line numbers. "
                "Check the line numbers while I am here and save inline CSS for when I leave."
            ),
            (
                "I can stay for only part of the review of inline CSS and line numbers. "
                "Check the inline CSS while I am here and save line numbers for when I leave."
            ),
        ),
    ),
    (
        (
            (
                "Use the smoke tests to check that products expand into polynomial "
                "terms and the regression tests to check that the derivative comes back evaluated. "
                "Complete the smoke tests before starting regression testing."
            ),
            (
                "Use the regression tests to check that products expand into polynomial "
                "terms and the smoke tests to check that the derivative comes back evaluated. "
                "Complete the smoke tests before starting regression testing."
            ),
        ),
        (
            (
                "On the checklist, returning an evaluated derivative sits directly above "
                "expanding products into polynomial terms. Run these checks from the bottom up."
            ),
            (
                "On the checklist, returning an evaluated derivative sits directly above "
                "expanding products into polynomial terms. Run these checks from the top down."
            ),
        ),
    ),
)
