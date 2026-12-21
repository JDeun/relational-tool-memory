EN = (
    (
        (
            (
                "Test whether shortest paths use edge weights and whether degree counts "
                "only incoming edges. "
                "Reserve the nine o'clock slot for paths and the eleven o'clock slot "
                "for indegree, both this morning."
            ),
            (
                "Test whether shortest paths use edge weights and whether degree counts "
                "only incoming edges. "
                "Reserve the eleven o'clock slot for paths and the nine o'clock slot "
                "for indegree, both this morning."
            ),
        ),
        (
            (
                "Verify that degree means indegree and that shortest paths account for "
                "edge weights. "
                "Schedule the degree check one day after the map launch and the path "
                "check one day before it."
            ),
            (
                "Verify that degree means indegree and that shortest paths account for "
                "edge weights. "
                "Schedule the degree check one day before the map launch and the path "
                "check one day after it."
            ),
        ),
    ),
    (
        (
            (
                "Check raw HTML rendering and the conversion of ordinary newlines to "
                "hard breaks. "
                "In this week's test calendar put HTML on Monday and newlines on "
                "Wednesday at noon."
            ),
            (
                "Check raw HTML rendering and the conversion of ordinary newlines to "
                "hard breaks. "
                "In this week's test calendar put HTML on Wednesday and newlines on "
                "Monday at noon."
            ),
        ),
        (
            (
                "Test whether single newlines produce hard breaks and whether raw HTML "
                "is allowed. "
                "Use the late shift for newlines and the early shift for HTML today. "
                "The shifts run back to back."
            ),
            (
                "Test whether single newlines produce hard breaks and whether raw HTML "
                "is allowed. "
                "Use the early shift for newlines and the late shift for HTML today. "
                "The shifts run back to back."
            ),
        ),
    ),
    (
        (
            (
                "Confirm that choices ignore case and that out-of-range integers are "
                "clamped. "
                "Use the earlier of our two appointments for choices and the later one "
                "for integers."
            ),
            (
                "Confirm that choices ignore case and that out-of-range integers are "
                "clamped. "
                "Use the later of our two appointments for choices and the earlier one "
                "for integers."
            ),
        ),
        (
            (
                "Test integer clamping at the range limits and case-insensitive "
                "matching of choices. "
                "The integer test is booked for next week and the choice test for this "
                "week. Keep those bookings."
            ),
            (
                "Test integer clamping at the range limits and case-insensitive "
                "matching of choices. "
                "The integer test is booked for this week and the choice test for next "
                "week. Keep those bookings."
            ),
        ),
    ),
    (
        (
            (
                "Check whether the field appears in repr and whether it counts toward "
                "equality. "
                "Test repr before the overnight migration and equality after the same "
                "migration."
            ),
            (
                "Check whether the field appears in repr and whether it counts toward "
                "equality. "
                "Test repr after the overnight migration and equality before the same "
                "migration."
            ),
        ),
        (
            (
                "Test whether equality depends on this field and whether repr displays "
                "it. "
                "Use the final day of our three-day trial for equality and the opening "
                "day for repr."
            ),
            (
                "Test whether equality depends on this field and whether repr displays "
                "it. "
                "Use the opening day of our three-day trial for equality and the final "
                "day for repr."
            ),
        ),
    ),
    (
        (
            (
                "Verify line numbering and the use of inline styles instead of CSS "
                "classes. "
                "Run the numbering test at 8 am and the styles test at 11 am on the day "
                "of the print run."
            ),
            (
                "Verify line numbering and the use of inline styles instead of CSS "
                "classes. "
                "Run the numbering test at 11 am and the styles test at 8 am on the day "
                "of the print run."
            ),
        ),
        (
            (
                "Inspect the inline CSS and the line numbers on the code listing. "
                "Do the CSS check during the afternoon workshop and the numbering check "
                "during the morning workshop today."
            ),
            (
                "Inspect the inline CSS and the line numbers on the code listing. "
                "Do the CSS check during the morning workshop and the numbering check "
                "during the afternoon workshop today."
            ),
        ),
    ),
    (
        (
            (
                "Check whether products expand into polynomial terms and whether "
                "derivatives come back evaluated. "
                "Allow one hour for each test. Start expansion two hours after setup "
                "and differentiation four hours after setup."
            ),
            (
                "Check whether products expand into polynomial terms and whether "
                "derivatives come back evaluated. "
                "Allow one hour for each test. Start expansion four hours after setup "
                "and differentiation two hours after setup."
            ),
        ),
        (
            (
                "Check derivative evaluation and expansion of products into polynomial "
                "terms. "
                "Schedule differentiation for June and expansion for May of this year. "
                "Run both tests as scheduled."
            ),
            (
                "Check derivative evaluation and expansion of products into polynomial "
                "terms. "
                "Schedule differentiation for May and expansion for June of this year. "
                "Run both tests as scheduled."
            ),
        ),
    ),
)
