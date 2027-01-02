"""Development operations and two descriptions of each input for context experiments."""

import rtm_failure_log_fresh as fresh
import rtm_failure_log_orientation as original

NAMES = original.logs.NAMES + fresh.NAMES


def run(name, marker, reverse, strict):
    """Execute the original in-memory operations and retain their native diagnostics."""
    source = original if name in original.logs.NAMES else fresh
    return source.run(name, marker, reverse, strict)


NOTES = {
    "json": (
        (
            "Parse quoted JSON text containing an unescaped U+0001 code point",
            "Read a JSON string with a literal nonprinting byte inside",
        ),
        (
            "Parse an object whose key has nothing after the colon",
            "Read JSON with a missing entry between colon and closing brace",
        ),
    ),
    "ini": (
        (
            "Read two assignments to the same key within one configuration section",
            "Load settings that define one property twice under the same heading",
        ),
        (
            "Parse a configuration assignment without any preceding group heading",
            "Read a bare key and value outside a named section",
        ),
    ),
    "base64": (
        (
            "Decode Base64 text prefixed with an exclamation mark",
            "Validate encoded bytes with extra punctuation outside the Base64 alphabet",
        ),
        (
            "Decode two Base64 letters without trailing equals signs",
            "Read an encoded group containing only two of four symbols",
        ),
    ),
    "utf8": (
        (
            "Decode UTF-8 text ending with the byte 0xFF",
            "Interpret letters followed by byte 255 as UTF-8",
        ),
        (
            "Parse an alphabetic word as a decimal integer",
            "Read a whole number from letters without any digits",
        ),
    ),
    "toml": (
        (
            "Load a quoted TOML value containing a literal U+0001",
            "Parse a configuration string with an unescaped nonprinting code point",
        ),
        (
            "Read a TOML list missing its right square bracket",
            "Parse a list assignment that ends immediately after one number",
        ),
    ),
    "csv": (
        (
            "Read a quoted field with an extra letter before the comma",
            "Parse tabular text containing stray text immediately outside closing quotes",
        ),
        (
            "Use two consecutive colons as the field separator",
            "Configure a table reader to separate columns with double colons",
        ),
    ),
    "hex": (
        (
            "Decode paired hex digits with an extra space at the end",
            "Pass a trailing blank to a converter that reads digit pairs",
        ),
        (
            "Read two G letters as a hexadecimal byte",
            "Decode a pair of letters beyond the base sixteen alphabet",
        ),
    ),
    "ascii": (
        (
            "Decode a byte sequence ending in 0xFF as ASCII",
            "Read byte 255 using a seven-bit text encoding",
        ),
        (
            "Parse an alphabetic word as a floating point number",
            "Read a decimal quantity from plain letters without digits",
        ),
    ),
    "shlex": (
        (
            "Split shell arguments ending in an unmatched double quote",
            "Tokenize a command that opens a quoted phrase at the end",
        ),
        (
            "Split a shell command ending in a lone backslash",
            "Tokenize command text with nothing following the final escape symbol",
        ),
    ),
    "xml": (
        (
            "Read XML whose opening and closing element names differ",
            "Parse markup that closes a different element from the one opened",
        ),
        (
            "Read XML referring to a named substitution never declared",
            "Resolve an undeclared ampersand reference inside an element",
        ),
    ),
    "datetime": (
        (
            "Construct a calendar date using month thirteen",
            "Supply thirteen as the month of a Gregorian date",
        ),
        (
            "Build a clock time with sixty in the minutes field",
            "Set the minute component to sixty without advancing the hour",
        ),
    ),
    "formatter": (
        (
            "Render a template ending with an unmatched right brace",
            "Format text containing a closing curly bracket without its partner",
        ),
        (
            "Use a dollar sign for conversion inside a replacement field",
            "Render a placeholder with an exclamation mark followed by a dollar sign",
        ),
    ),
    "regex": (
        (
            "Compile a pattern ending in an opening square bracket",
            "Build a regular expression with an unfinished bracketed class",
        ),
        (
            "Compile a pattern with an extra closing round bracket",
            "Parse a regular expression that closes a group never opened",
        ),
    ),
    "ipaddress": (
        (
            "Parse an IPv4 address with letters in its final component",
            "Read three dotted numbers followed by an alphabetic address segment",
        ),
        (
            "Read an IPv4 address consisting of just three dotted components",
            "Parse a word and two numbers separated by dots as IPv4",
        ),
    ),
    "struct": (
        (
            "Pack several bytes into a binary field for one character",
            "Write a multibyte payload into a single byte slot",
        ),
        (
            "Pack a byte sequence without the requested Boolean argument",
            "Supply only one value for paired text and flag fields",
        ),
    ),
    "zlib": (
        (
            "Try decompressing plain text prefixed with two exclamation marks",
            "Treat punctuation followed by letters as compressed binary data",
        ),
        (
            "Inflate compressed data missing its final checksum byte",
            "Decompress a valid payload with the last byte removed",
        ),
    ),
}
