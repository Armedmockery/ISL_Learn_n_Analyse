"""
Composes ISL number-sign sequences into numeric values.
Verified against ISLRTC Numbers videos: see data/metadata/composition_tests.csv.

Rule: digits stick together → Hundred multiplies → Thousand/Lakh/Crore bank the section.
Example: ['1', '0', 'Thousand'] → 10000
"""

DIGITS = {str(n): n for n in range(10)}
ALIASES = {'Zero': '0', 'One': '1', 'Two': '2', 'Three': '3', 'Four': '4',
           'Five': '5', 'Six': '6', 'Seven': '7', 'Eight': '8', 'Nine': '9'}
HUNDRED = {'Hundred': 100}
BIG_PLACE = {'Thousand': 1_000, 'Lakh': 1_00_000, 'Crore': 1_00_00_000}

SIGN_CLASSES = list(DIGITS) + list(HUNDRED) + list(BIG_PLACE)   # the 14 signs to recognise


def compose(tokens):
    """Convert a list of recognised sign tokens into a number."""
    total, section, pending = 0, 0, 0
    for t in tokens:
        t = ALIASES.get(t, t)
        if t in DIGITS:
            pending = pending * 10 + DIGITS[t]
        elif t in HUNDRED:
            section += (pending or 1) * 100
            pending = 0
        elif t in BIG_PLACE:
            total += ((section + pending) or 1) * BIG_PLACE[t]
            section = pending = 0
        else:
            raise ValueError(f"Unknown sign: {t}")
    return total + section + pending
