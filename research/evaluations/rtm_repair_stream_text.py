"""English change notices for six pairs of independently testable behaviors."""

NOTICES = (
    (
        (
            "Check the order of object keys in the new JSON output.",
            "The serializer's key sorting policy may have changed.",
            "Could you send a record with zebra before apple and see how the fields come back?",
            "The build team wants to compare two exports made from dictionaries filled in opposite orders.",
            "We're checking whether JSON property names get sorted, with escaping of non-ASCII text outside the ticket.",
            "Set the question of Unicode escapes aside and look at the sequence of keys in the exported object.",
        ),
        (
            "Retest how the JSON encoder escapes non-ASCII characters.",
            "The representation of accented letters in serialized strings needs review.",
            "Can someone show me exactly what the download looks like for a café in Zürich?",
            "Try putting a snowman in the display name and check what lands between the quotes in the export.",
            "Key ordering belongs to another team, while our check covers backslash escapes for characters beyond ASCII.",
            "The open question is how JSON writes non-ASCII text, regardless of the order it gives the object keys.",
        ),
    ),
    (
        (
            "HTML escaping of quotation marks may differ in this release.",
            "Review how the markup encoder handles single and double quotes.",
            "What would a visitor's nickname in double quotes look like in the page source after rollout?",
            "We've got an apostrophe in the shop name and want to see how the template writes it into an attribute.",
            "Reading character references is a separate job from this review of how quotes are escaped on output.",
            "The template ticket covers encoding quotation marks and leaves conversion of incoming HTML entities out of scope.",
        ),
        (
            "Check how the HTML reader decodes character references.",
            "Entity expansion in incoming markup could be affected.",
            "Could we preview a headline that comes in as Fish &amp; Chips on the staging site?",
            "A supplier spells the copyright symbol as &#169; in the feed, and we'd like to see what the importer makes of it.",
            "Investigate how the reader interprets HTML entities without testing how the writer escapes quotes.",
            "You can skip outbound quotation mark handling and concentrate on decoding numeric references in the source text.",
        ),
    ),
    (
        (
            "Check whether the new text pipeline applies NFC composition.",
            "Unicode handling of base letters and combining marks is under review.",
            "When an e arrives with a separate acute accent, how many code points come out of the importer?",
            "The indexer team wants to compare two spellings of café that look identical but store the accent differently.",
            "The migration review concerns NFC normalization alone, leaving non-ASCII case folding for a later pass.",
            "Keep letter case out of this test and check whether a combining mark joins its base character under NFC.",
        ),
        (
            "Non-ASCII case folding needs a compatibility check.",
            "The update may affect caseless matching of Unicode text.",
            "Will a search for STRASSE pick up a street entered as Straße on the new build?",
            "Our Greek editors want to try both forms of lowercase sigma in the same search box before launch.",
            "NFC composition is outside the search ticket about folding non-ASCII letters for comparison.",
            "Retest Unicode case folding on its own and leave the treatment of combining accents to the normalization review.",
        ),
    ),
    (
        (
            "The POSIX lexer may interpret a hash mark differently.",
            "Verify how the tokenizer handles comments introduced by #.",
            "What tokens do we get back from a line with a reminder after a hash sign?",
            "Someone put #blue at the end of a list of paint names and wants to know what the reader will make of it.",
            "Set aside the whitespace splitting rule for punctuation and trace what happens after a hash sign in the input.",
            "This parser check is about # as a comment opener, leaving punctuation within space-delimited words for another ticket.",
        ),
        (
            "Review whitespace splitting in the POSIX tokenizer.",
            "Check whether punctuation stays within a token between spaces.",
            "Will red,green come through as one entry or several when there's no gap around the comma?",
            "The release crew wants a token count for a row with a semicolon tucked between two names.",
            "We need to see how punctuation fits into whitespace-delimited tokens, with hash comments excluded from this review.",
            "How # starts a comment is beside the point here as we're checking word boundaries around punctuation without spaces.",
        ),
    ),
    (
        (
            "Line wrapping of overlong words may have changed.",
            "Retest whether a word can split across lines.",
            "What happens to a product code that's wider than the whole label and has no spaces?",
            "Could we try the narrow layout with a really long surname and see where the line ends?",
            "Trailing spaces are a separate concern from the wrapper's treatment of words wider than the line.",
            "Check how an oversized word breaks in the preview and leave removal of end-of-line blanks off the list.",
        ),
        (
            "Inspect trailing whitespace on wrapped lines.",
            "The wrapper may handle spaces at line endings differently.",
            "Can you show the invisible characters after the final word on each row of the preview?",
            "The layout editor wants a character count at the right margin where a run of blanks meets a line break.",
            "This check covers trimming whitespace at the end of a line without considering breaks inside long words.",
            "Leave oversized words to the typography team and look for spaces just before each wrap point.",
        ),
    ),
    (
        (
            "Check whether the running totals include an initial zero.",
            "The starting value emitted by the accumulator needs review.",
            "Does the tally show a row for the empty basket before any items go in?",
            "Please try the counter with three deliveries and see whether the list of totals starts at zero or at the opening delivery.",
            "Our review concerns the zero at the start of accumulation, leaving unmatched items from unequal lists for another ticket.",
            "Skip the question of leftover entries when pairing streams and check the starting zero in the cumulative sequence.",
        ),
        (
            "Check whether unmatched items survive when two sequences are zipped.",
            "Pairing of unequal-length streams could be affected by the update.",
            "Where do the spare photos go if the list of captions runs out halfway through the album?",
            "The events desk has five names and three seat numbers and wants to see how many rows the merge produces.",
            "The accumulator's initial zero is outside this investigation of leftover values from pairing two uneven sequences.",
            "Test what happens to the remaining items when one stream ends before its partner, without checking whether the running total starts at zero.",
        ),
    ),
)
