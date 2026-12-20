"""Deployment notes describing the subject of a possible behavior change."""

NOTICES = (
    (
        (
            "The CSV reader may interpret quotation marks differently.",
            "Review how the importer handles commas inside quoted fields.",
            'Can someone try a shop name like "Baker, Reed" in the new import job?',
            "The catalog team wants a column count on a row where double quotes surround a whole list of colors.",
            "This release check covers quote handling in CSV fields and excludes spaces after separators.",
            "Leave padding after commas to the other ticket and try a delimiter enclosed in quotation marks here.",
        ),
        (
            "Check for changes in how CSV handles spaces after a delimiter.",
            "Leading blanks in fields following a comma need review.",
            "Will the gap between the comma and the town name matter when we reload the address book?",
            "Our supplier pads each price with a couple of spaces right after the separator, so please test that layout.",
            "Quote interpretation is outside this review of whitespace immediately after each field separator.",
            "We need a verdict on blanks following commas before rollout, with quoted values left off the checklist.",
        ),
    ),
    (
        (
            "Retest the capitalization of INI option names.",
            "The configuration reader may compare keys differently by case.",
            "Can the new build tell LogDir and logdir apart in the same section?",
            "Ops wants a dry run with a setting written in capitals and looked up in lowercase.",
            "The migration ticket excludes variable expansion and concerns letter case in configuration keys.",
            "Check how mixed case affects option lookup and leave placeholder substitution for another release.",
        ),
        (
            "Variable interpolation in configuration values needs a compatibility check.",
            "This update could affect references to other INI settings.",
            "Will a path like %(home)s/logs still point where we expect on staging?",
            "The host line borrows the server name from another entry, and that's the bit I'd check before we ship.",
            "Follow the substitution of named settings inside values without testing the capitalization of option names.",
            "Key case is off the agenda for today's review of how the parser fills in variable references.",
        ),
    ),
    (
        (
            "The regex wildcard may handle line breaks differently.",
            "Check how a dot matches a newline in this build.",
            "Could someone try the pattern a.b with the two letters on separate lines?",
            "We're looking into what the period in our search expression does when it hits the end of a log line.",
            "The scanner review concerns a dot crossing a line break, with case sensitivity outside its remit.",
            "Skip the upper and lower case examples for now and run the dot wildcard against a newline.",
        ),
        (
            "Review case sensitivity in regular expression searches.",
            "The patch could affect how patterns match uppercase and lowercase text.",
            "Do we get the same hits for Zebra and zebra if the rule says ZEBRA?",
            "Try spelling the alert word in mixed capitals before we sign off on the scanner.",
            "Newline tests for the dot wildcard can wait while we investigate matching letters of different case.",
            "The only regex behavior in question is case matching, so leave the treatment of line breaks by dots to another team.",
        ),
    ),
    (
        (
            "The decimal rounding rule may be different in this release.",
            "Verify which way decimal results round.",
            "Where does a reading land when it falls exactly halfway between two marks on the display?",
            "The packing crew wants to know which whole number a fractional quantity ends up on in the new labeler.",
            "Keep the number of significant digits fixed for this test of rounding direction.",
            "How the calculator chooses between neighboring decimal values is under review, with the precision limit outside the brief.",
        ),
        (
            "Check the significant digit limit for decimal calculations.",
            "Arithmetic precision may be affected by this deployment.",
            "How many meaningful figures can we carry through a long chain of multiplications on the new build?",
            "The lab has asked how many digits it can count on in a quotient like one seventh.",
            "Our concern is the number of significant figures in each result, leaving the choice of rounding direction aside.",
            "Set aside the rule for halfway cases and establish how many digits the decimal context allows.",
        ),
    ),
    (
        (
            "Review whether blank query parameters survive URL parsing.",
            "The treatment of empty values in a query string may vary after deployment.",
            "What does the search page get back for the tag in ?tag=&page=3 on staging?",
            "Try submitting the filter form with a name and an equals sign but nothing after it.",
            "We need to check the fate of keys with empty values in the query, independently of any decoding of plus signs.",
            "Decoding the plus character is a separate issue from this ticket about retaining blank query fields.",
        ),
        (
            "Check how the URL parser decodes plus signs in queries.",
            "The handling of a literal + in a query value needs review.",
            "Can we see what comes through as the town name for ?town=New+York on the preview site?",
            "Support wants to try a search link with a plus between the words and see what lands in the box.",
            "Ignore the question of retaining empty parameters and trace the decoding of a plus sign in a populated value.",
            "This rollout check is about the meaning of + in a URL query and leaves blank parameter handling to the forms team.",
        ),
    ),
    (
        (
            "SQLite LIKE searches may differ in case sensitivity.",
            "Verify how LIKE compares upper and lower case letters.",
            "Will a LIKE pattern of oak% find a row named Oakwood on the upgraded database?",
            "The directory team is trying mixed capitals in a wildcard lookup before the next SQLite release.",
            "Leave the sort position of NULL entries alone and concentrate on capitalization in LIKE patterns.",
            "Case matching by LIKE is the subject of the database ticket, which excludes the ordering of missing values.",
        ),
        (
            "Check where NULL values appear in sorted SQLite results.",
            "The placement of missing entries under ORDER BY needs review.",
            "Where do books with no publication date land when the catalog is sorted by year?",
            "Could you sort the guest list by arrival time and see where the rows with no timestamp turn up?",
            "Only the ordering of NULL rows is under investigation here, so skip case sensitivity checks for LIKE.",
            "The team handling letter case in LIKE has a separate brief from ours on where ORDER BY places NULL values.",
        ),
    ),
)
