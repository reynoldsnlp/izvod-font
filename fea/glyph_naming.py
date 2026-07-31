"""Shared ASCII-safe glyph naming: font/FEA glyph names must be plain ASCII
per the AFDKO convention (confirmed the hard way -- naming glyphs with raw
Cyrillic characters silently mangled into garbage bytes, e.g. "п" came out
as "Ð¿" once round-tripped through fontTools). Uses the standard "uniXXXX"
hex-codepoint convention.
"""


def safe_glyph_name(name: str) -> str:
    """'п' -> 'uni043F'; 'п.alt5' -> 'uni043F.alt5'.

    A single-character name (even a literal '.') is always the base-letter
    case, never "letter.suffix" -- checked by length, not just "'.' in
    name", since a bare '.' (period, a real neighbor character in the
    corpus) would otherwise wrongly split into an empty letter + suffix.
    """
    if len(name) > 1 and "." in name:
        letter, suffix = name.split(".", 1)
        return f"uni{ord(letter):04X}.{suffix}"
    return f"uni{ord(name):04X}"
