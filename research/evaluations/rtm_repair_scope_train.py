"""Matched training tickets for the six development tool families."""

PAIRS = (
    (  # CSV
        (
            "Check quoted fields today. Defer trimming spaces after commas.",
            "Defer quoted fields today. Check trimming spaces after commas.",
        ),
        (
            "Spaces after separators are stable. Quoted commas need review.",
            "Spaces after separators need review. Quoted commas are stable.",
        ),
        (
            "Quote handling remains unchecked. Skipping leading spaces passed inspection.",
            "Quote handling passed inspection. Skipping leading spaces remains unchecked.",
        ),
        (
            "Leave spaces after commas out of scope. Prioritize quotes around fields.",
            "Prioritize spaces after commas. Leave quotes around fields out of scope.",
        ),
    ),
    (  # ConfigParser
        (
            "Variable substitution is covered. Key capitalization still needs a test.",
            "Variable substitution still needs a test. Key capitalization is covered.",
        ),
        (
            "Retaining mixed case in keys is due today. Expanding value references can wait.",
            "Retaining mixed case in keys can wait. Expanding value references is due today.",
        ),
        (
            "Recheck option name casing and skip placeholder expansion.",
            "Skip option name casing and recheck placeholder expansion.",
        ),
        (
            "The team cleared value interpolation but flagged case preservation in keys.",
            "The team flagged value interpolation but cleared case preservation in keys.",
        ),
    ),
    (  # Regex
        (
            "Test whether dots match newlines. Ignore whether searches respect case.",
            "Ignore whether dots match newlines. Test whether searches respect case.",
        ),
        (
            "Case insensitive matching is unchanged. Dot behavior at line breaks changed.",
            "Case insensitive matching changed. Dot behavior at line breaks is unchanged.",
        ),
        (
            "Postpone the check on letter case. Run the check on dots spanning newlines.",
            "Run the check on letter case. Postpone the check on dots spanning newlines.",
        ),
        (
            "Matching a line break with a dot is in scope. Ignoring capitalization is excluded.",
            "Matching a line break with a dot is excluded. Ignoring capitalization is in scope.",
        ),
    ),
    (  # JSON
        (
            "Escaping accented letters passed. Sorting object keys awaits verification.",
            "Escaping accented letters awaits verification. Sorting object keys passed.",
        ),
        (
            "Give key ordering priority today. Leave non-ASCII escaping for tomorrow.",
            "Leave key ordering for tomorrow. Give non-ASCII escaping priority today.",
        ),
        (
            "Exclude Unicode escape sequences from this review. Include alphabetical key order.",
            "Include Unicode escape sequences. Exclude alphabetical key order from this review.",
        ),
        (
            "The exporter may have changed key sorting but retained non-ASCII character escaping.",
            "The exporter retained key sorting but may have changed non-ASCII character escaping.",
        ),
    ),
    (  # HTML
        (
            "Escaping quotation marks is the open issue. Decoding entities is settled.",
            "Escaping quotation marks is settled. Decoding entities is the open issue.",
        ),
        (
            "Inspect how quotes are escaped. Set aside how character references are decoded.",
            "Set aside how quotes are escaped. Inspect how character references are decoded.",
        ),
        (
            "Entity decoding already has coverage. Quote escaping lacks coverage.",
            "Entity decoding lacks coverage. Quote escaping already has coverage.",
        ),
        (
            "Converting references to characters can wait. Escaping apostrophes needs attention now.",
            "Converting references to characters needs attention now. Escaping apostrophes can wait.",
        ),
    ),
    (  # Unicode
        (
            "Case folding looks stable. Combining letters with accents warrants a check.",
            "Case folding warrants a check. Combining letters with accents looks stable.",
        ),
        (
            "Defer multilingual case folding and review composition of accented characters.",
            "Review multilingual case folding and defer composition of accented characters.",
        ),
        (
            "Check NFC composition in this release. Carry case folding into the next review.",
            "Carry NFC composition into the next review. Check case folding in this release.",
        ),
        (
            "Joining letters with combining marks is untested. Folding case across languages is verified.",
            "Joining letters with combining marks is verified. Folding case across languages is untested.",
        ),
    ),
)
