"""Matched review requests and separate historical tickets for each topic."""

PAIRS = (
    (
        (
            "Review suffix removal from compound filenames and defer how shared path prefixes are measured.",
            "Defer suffix removal from compound filenames and review how shared path prefixes are measured.",
        ),
        (
            "Skip the component versus character prefix test and check how many extensions the stem drops.",
            "Check the component versus character prefix test and skip how many extensions the stem drops.",
        ),
        (
            "The archive ticket covers stems with multiple suffixes and excludes prefix matching at directory boundaries.",
            "The archive ticket excludes stems with multiple suffixes and covers prefix matching at directory boundaries.",
        ),
        (
            "Prefix matching within folder names can wait while stripping stacked extensions needs attention.",
            "Prefix matching within folder names needs attention while stripping stacked extensions can wait.",
        ),
    ),
    (
        (
            "Leave ISO versus Sunday week numbering aside and inspect millisecond precision in timestamps.",
            "Inspect ISO versus Sunday week numbering and leave millisecond precision in timestamps aside.",
        ),
        (
            "This release check includes fractional seconds in ISO output but omits the calendar week convention.",
            "This release check omits fractional seconds in ISO output but includes the calendar week convention.",
        ),
        (
            "The report team can postpone the week numbering rule but should verify seconds versus milliseconds.",
            "The report team should verify the week numbering rule but can postpone seconds versus milliseconds.",
        ),
        (
            "Focus on the precision of ISO time strings and set aside the choice between ISO and Sunday weeks.",
            "Set aside the precision of ISO time strings and focus on the choice between ISO and Sunday weeks.",
        ),
    ),
    (
        (
            "Check sample versus population deviation and skip the choice of lower or upper median.",
            "Skip sample versus population deviation and check the choice of lower or upper median.",
        ),
        (
            "Selection between the middle observations is outside scope while the standard deviation divisor is under review.",
            "Selection between the middle observations is under review while the standard deviation divisor is outside scope.",
        ),
        (
            "Audit the sample versus population formula for standard deviation and leave the median selection rule for later.",
            "Leave the sample versus population formula for standard deviation for later and audit the median selection rule.",
        ),
        (
            "The dashboard brief rules out testing which middle value wins and calls for testing sample versus population spread.",
            "The dashboard brief calls for testing which middle value wins and rules out testing sample versus population spread.",
        ),
    ),
    (
        (
            "Ignore ratio versus floating point display and verify the maximum denominator.",
            "Verify ratio versus floating point display and ignore the maximum denominator.",
        ),
        (
            "The approximation limit on denominators belongs in this review and the choice of fraction or decimal output can wait.",
            "The approximation limit on denominators can wait and the choice of fraction or decimal output belongs in this review.",
        ),
        (
            "On the recipe card, defer how ratios are printed and review the cap on the bottom number.",
            "On the recipe card, review how ratios are printed and defer the cap on the bottom number.",
        ),
        (
            "Include denominator limits in the audit but exclude rendering an exact ratio versus a float.",
            "Exclude denominator limits from the audit but include rendering an exact ratio versus a float.",
        ),
    ),
    (
        (
            "Look into filename storage in the gzip header and pass over the amount of decompressed text read.",
            "Pass over filename storage in the gzip header and look into the amount of decompressed text read.",
        ),
        (
            "Reading a line versus the full log is off the checklist but recording the original name in the header is on it.",
            "Reading a line versus the full log is on the checklist but recording the original name in the header is off it.",
        ),
        (
            "The archive review concerns the optional filename field and leaves out stopping at the opening line.",
            "The archive review leaves out the optional filename field and concerns stopping at the opening line.",
        ),
        (
            "Defer the choice between line and whole file reads and examine filename inclusion in the header.",
            "Examine the choice between line and whole file reads and defer filename inclusion in the header.",
        ),
    ),
    (
        (
            "Skip newline handling in diff headers and check case sensitivity in sequence comparison.",
            "Check newline handling in diff headers and skip case sensitivity in sequence comparison.",
        ),
        (
            "The patch review covers matching letters across case and excludes line endings on the diff headings.",
            "The patch review excludes matching letters across case and covers line endings on the diff headings.",
        ),
        (
            "Leave trailing newlines on header lines for another ticket and investigate how capitals affect sequence matches.",
            "Investigate trailing newlines on header lines and leave how capitals affect sequence matches for another ticket.",
        ),
        (
            "Case differences during alignment need review while line breaks after diff headers can wait.",
            "Case differences during alignment can wait while line breaks after diff headers need review.",
        ),
    ),
)


# Each family contains two channels. Within each channel the two entries
# concern the two respective behaviors in the matched requests above.
PAST = (
    (
        (
            "Check the stem returned for a backup named atlas.tar.gz.",
            "Find the shared prefix of the directories named catalog and cattle under the same parent.",
        ),
        (
            "Determine whether building a stem removes the whole suffix chain or just the final extension.",
            "Verify whether prefix comparison uses complete path components or individual characters.",
        ),
    ),
    (
        (
            "Inspect the ISO timestamp of a camera frame captured a quarter second after noon.",
            "Check the week number printed for the Sunday just after New Year.",
        ),
        (
            "Determine whether ISO timestamps show milliseconds or stop at whole seconds.",
            "Identify whether week labels follow ISO rules or count weeks beginning on Sunday.",
        ),
    ),
    (
        (
            "Check which standard deviation the lab reports for a tray of readings.",
            "Find which middle score the median picker uses for an even roster.",
        ),
        (
            "Verify whether standard deviation treats the observations as a sample or a population.",
            "Establish whether the median selects the lower or upper central value.",
        ),
    ),
    (
        (
            "Check the denominator allowed when approximating the scale of a miniature.",
            "Inspect how a share of one third appears on the display.",
        ),
        (
            "Determine whether fraction approximation imposes a bound on the denominator.",
            "Verify whether the formatter prints the exact ratio or a floating point value.",
        ),
    ),
    (
        (
            "Look for the name forecast.txt in the compressed archive header.",
            "Check how much of a multiline diary the gzip reader returns.",
        ),
        (
            "Verify whether the compressor includes the source filename in the header.",
            "Determine whether decompression reads through the opening line or returns the entire text.",
        ),
    ),
    (
        (
            "Compare the sequences Maple and maple in the revision viewer.",
            "Inspect the line break after the old file heading in a generated patch.",
        ),
        (
            "Determine whether sequence comparisons distinguish uppercase from lowercase letters.",
            "Verify whether generated diff headers retain their terminating newlines.",
        ),
    ),
)
