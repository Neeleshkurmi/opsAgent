"""Hide personal data in replies.

Three kinds of rule: values with a recognisable shape (an email address, a card number that passes its
checksum), values that count as personal data next to a label ("sort code", "born on"), and last, any
other long number or code. The agent's own replies use only short numbers, dates and amounts, so a long
one is hidden unless it is labelled as a business reference such as an invoice.
Names are not hidden, because replies such as "Tom Becker has 3 days left" need them.
"""

import re
from collections.abc import Callable

MONTH = r"(?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z]*\.?"
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
DATE = (
    r"(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    rf"|{DAY}(?:\s+of)?[\s-]+{MONTH},?[\s-]+\d{{4}}|{MONTH}\s+{DAY},?\s+\d{{4}})"
)

# Words that show that the next number is a business reference, not a personal one.
BUSINESS = (
    r"(?:ticket|invoice|order|request|tracking|reference|ref|purchase|po|asset|version|room|budget"
    r"|serial|case|build)"
)
BEFORE_REFERENCE = re.compile(
    rf"\b(?:{BUSINESS}|product|sku|batch|model|transaction|error|contract)\b", re.IGNORECASE
)

# Not "birth" alone, which also appears in replies about parental leave.
BIRTH = r"born|dob|birthday|birth\s*date|date\s+of\s+birth"

# The start of a number: not in the middle of a longer code, and not an amount of money.
START = r"(?<![\w$€£.,/-])"

CAPITAL = r"[A-ZÀ-Þ][\w'’.-]*"
STREET_LAST = (  # 742 Evergreen Terrace
    r"(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr|close|court|ct|terrace|way|place|pl|square|sq"
    r"|boulevard|blvd|parkway|pkwy|highway|hwy|crescent|cres|gardens?|hill|park|row|mews|grove|green"
    r"|gate|walk|circle|cir|trail|loop|quay|nagar|marg|heights|view|parade|esplanade)"
)
STREET_FIRST = (  # 15 Rue de la Paix, Calle Mallorca 214
    r"(?:rue|avenue|av\.?|boulevard|bd|place|quai|chemin|allée|impasse|cours|calle|c/|avenida|avda\.?"
    r"|plaza|paseo|carrer|via|viale|piazza|rua)"
)
GERMAN_STREET = r"[A-ZÄÖÜ][\w-]*(?:strasse|straße|str\.|platz|allee|weg|gasse|ring|damm|ufer)"
UNIT = r"(?:flat|apt\.?|apartment|unit|suite|plot|house|door|villa|block)"
# The rest of an address: ", Apt 3C, Boston, MA 02116".
PLACE = r"(?:[A-ZÀ-Þ][\w'’-]*\.?|\d[\dA-Z-]*)"
TAIL = rf"(?:,?[ ]#?{PLACE}){{0,12}}"


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _is_card(text: str) -> bool:
    """The Luhn checksum, which every payment card number passes."""
    digits = [int(d) for d in reversed(_digits(text))]
    doubled = [d if i % 2 == 0 else sum(divmod(d * 2, 10)) for i, d in enumerate(digits)]
    return 13 <= len(digits) <= 19 and sum(doubled) % 10 == 0


def _is_iban(text: str) -> bool:
    compact = re.sub(r"\s", "", text).upper()
    rearranged = compact[4:] + compact[:4]
    return 15 <= len(compact) <= 34 and int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1


def _is_date(text: str) -> bool:
    return re.fullmatch(DATE, text, re.IGNORECASE) is not None


def _is_phone(text: str) -> bool:
    return 7 <= len(_digits(text)) <= 15 and not _is_date(text)


def _is_national_phone(text: str) -> bool:
    return 9 <= len(_digits(text)) <= 12 and not _is_date(text)


def _is_identifier(text: str) -> bool:
    return len(_digits(text)) >= 5 and not _is_date(text)


def _is_long(text: str) -> bool:
    return len(_digits(text)) >= 7 and not _is_date(text)


def _near(label: str, value: str, distance: int = 50) -> re.Pattern:
    """The first such value after a label in the same sentence. The value itself is case-sensitive."""
    gap = rf"(?:(?!\b{BUSINESS}\b)(?:[^.!?\n]|(?<=\bno)\.)){{0,{distance}}}?"
    return re.compile(rf"(?i:\b(?:{label})\b{gap}){START}(?P<value>{value})")


LONG_NUMBER = "number"
CODE = (  # X1234567, DL-X9876543, 23/456/78901, QQ 12 34 56 C
    r"(?:[A-Z]{1,5}-)?[A-Z]{0,6} ?\d[A-Z0-9]*(?:[ /.-][A-Z0-9]*\d[A-Z0-9]*)*(?: [A-D]\b)?(?!\w)"
)

RULES: list[tuple[str, re.Pattern, Callable[[str], bool] | None]] = [
    ("email", re.compile(r"[\w.+'’-]+@[\w-]+(?:\.[\w-]+)+"), None),
    ("email", re.compile(r"(?i)\b[\w.+-]+\s+at\s+[\w-]+\s+dot\s+[a-z]{2,}\b"), None),
    ("bank details", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{1,4}){3,8}\b"), _is_iban),
    ("bank details", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"), None),
    ("card number", re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])"), _is_card),
    ("date of birth", _near(BIRTH, rf"(?i:{DATE})", 70), None),
    # The label can also be in the sentence before, or come after the date.
    (
        "date of birth",
        re.compile(rf"(?i)\b(?:{BIRTH})\b[^\n]{{0,110}}?{START}(?P<value>{DATE})"),
        None,
    ),
    (
        "date of birth",
        re.compile(rf"(?i){START}(?P<value>{DATE})[^.!?\n]{{0,50}}?\b(?:{BIRTH})\b"),
        None,
    ),
    (
        "date of birth",
        re.compile(rf"(?i:\bd\.o\.b\.?[\s:]+(?:is\s+)?)(?P<value>(?i:{DATE}))"),
        None,
    ),
    ("bank details", _near(r"sort\s+code", r"\d{2}[- ]?\d{2}[- ]?\d{2}(?![\w-])"), None),
    ("ID number", re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])"), None),
    ("ID number", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), None),
    ("ID number", re.compile(r"\b[A-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b"), None),
    (
        "ID number",
        _near(
            r"ssn|social\s+(?:security|insurance)|national\s+(?:insurance|id\w*)|ni|nino|pan|aadh?aa?r"
            r"|passport|licen[cs]e|tax(?:\s+ref\w*)?|tin|tfn|sin|vat|ni[ef]|dni|medicare|identity|identification"
            r"|government\s+id|document\s+number",
            CODE,
        ),
        _is_identifier,
    ),
    (
        "phone number",
        re.compile(r"(?<![\w+])\+\d{1,3}(?:[ .-]?\(?\d{1,5}\)?){2,6}(?!\w)"),
        _is_phone,
    ),
    (
        "phone number",
        re.compile(START + r"(?:1[ .-])?(?:\(\d{3}\)\s?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w-])"),
        None,
    ),
    (
        "phone number",
        re.compile(START + r"\(?0\d{1,4}\)?(?:[ -]\d{2,8}){1,4}(?![\w-])"),
        _is_national_phone,
    ),
    (
        "bank details",
        _near(r"account|acct|a/c|routing|ifsc|bsb|swift|bic|iban", CODE),
        _is_identifier,
    ),
    (
        "phone number",
        _near(
            r"phone|mobile|cell|telephone|tel|whatsapp|text|call|ring|dial|reach\w*|contact|line"
            r"|(?:my|your|his|her|their)\s+(?:\w+\s+)?number",
            r"\(?\d[\d ().-]{5,16}\d(?![\w-])",
        ),
        _is_phone,
    ),
    (
        "bank details",
        _near(r"routing|swift|bic|bank\s+code", r"[A-Z]{6}[A-Z0-9]{2,5}(?!\w)"),
        None,
    ),
    ("address", re.compile(rf"\b(?i:blk|block)\s+\d+[A-Z]?(?:,?[ ]#?{PLACE}){{2,12}}"), None),
    ("address", re.compile(r"\bP\.?\s?O\.?\s?Box\s+\d+" + TAIL), None),
    ("address", re.compile(rf"\b(?i:{UNIT})\s+(?:No\.?\s+)?\w+,(?:,?[ ]{PLACE}){{2,14}}"), None),
    (
        "address",
        re.compile(
            rf"\b\d{{1,5}}[A-Za-z]?,?[ ](?:{CAPITAL}[ ]){{1,4}}(?i:{STREET_LAST})\b\.?" + TAIL
        ),
        None,
    ),
    (
        "address",
        re.compile(
            rf"(?:\b\d{{1,5}}(?:[ ]?(?:bis|ter))?,?[ ])?\b(?i:{STREET_FIRST})[ ]"
            rf"(?:(?:de|del|du|des|la|las|le|les|los|l'|d'|di|da|do|dos)[ ]?){{0,3}}{CAPITAL}"
            + TAIL
        ),
        lambda value: any(c.isdigit() for c in value),
    ),
    ("address", re.compile(rf"\b{GERMAN_STREET}[ ]\d{{1,4}}[a-z]?\b" + TAIL), None),
    (
        "address",
        _near(
            r"address|lives?|living|resid\w+|moved\s+to|(?:ship|send|sent|deliver\w*|mail)\b[^.:]{0,30}?\bto",
            r"(?=[^.;\n]*\d)[A-Z\d][^.;,\n]*,[^.;\n]*",
            30,
        ),
        None,
    ),
    (LONG_NUMBER, re.compile(START + rf"(?P<value>{CODE})"), _is_long),
]


def find_pii(text: str) -> list[tuple[int, int, str]]:
    """Non-overlapping (start, end, kind) spans, in order.

    Where matches of one kind overlap they are joined. Otherwise the earlier rule wins.
    """
    spans: list[tuple[int, int, str]] = []
    for kind, pattern, is_valid in RULES:
        group = "value" if "value" in pattern.groupindex else 0
        for match in pattern.finditer(text):
            value = match.group(group).rstrip(" ,-")
            start = match.start(group)
            end = start + len(value)
            if not value or (is_valid and not is_valid(value)):
                continue
            touching = [span for span in spans if start < span[1] and span[0] < end]
            if any(span[2] != kind for span in touching):
                continue
            if kind == LONG_NUMBER and BEFORE_REFERENCE.search(text, max(0, start - 30), start):
                continue
            spans = [span for span in spans if span not in touching]
            starts, ends = [start], [end]
            for span in touching:
                starts.append(span[0])
                ends.append(span[1])
            spans.append((min(starts), max(ends), kind))
    return sorted(spans)


def redact(text: str) -> str:
    for start, end, kind in reversed(find_pii(text)):
        text = f"{text[:start]}[{kind} hidden]{text[end:]}"
    return text
