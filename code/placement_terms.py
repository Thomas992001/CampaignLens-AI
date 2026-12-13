"""Read explicit permissions separately from semantic similarity."""

import re
import unicodedata


def brand_in(brand, question):
    """Ignore typographic apostrophes without joining unrelated words."""

    def key(s):
        s = re.sub(r"[’']s\b", "", s, flags=re.IGNORECASE)
        return " ".join(re.findall(r"\w+", re.sub("[’‘']", "", s.casefold())))

    return f" {key(brand)} " in f" {key(question)} "


def normalize(question):
    """Keep copied ad text untouched. Normalize only supported request labels."""
    question = unicodedata.normalize("NFC", question)
    question = re.sub(r"\bstill[\s‐‑–-]+image\b", "still-image", question, flags=re.IGNORECASE)
    return re.sub(
        r"\b(?:for placement approval,\s*the shipped (?:creative|ad) must use"
        r"|placement approval requires the shipped (?:ad|creative) to use"
        r"|(?:to qualify for|to obtain|to receive) placement approval,?\s*"
        r"(?:the )?(?:shipped |supplied )?(?:ad|creative) (?:must|needs to) use"
        r"|(?:the )?(?:shipped |supplied )?(?:ad|creative) (?:is )?approved only if it uses)\b",
        "Placement approval requires the shipped creative to use",
        question,
        flags=re.IGNORECASE,
    )


def required_copy(question):
    """Return (kind, literal) pairs for explicit caption requirements."""
    return re.findall(
        r"""\bexact (line|words?|phrase|text|wording)\s*[:=]?\s*[“"‘'](.+?)[”"’'](?=[\s.,!?;:]|$)""",
        question,
        flags=re.IGNORECASE,
    )


def matches_copy(caption, requirements):
    caption = unicodedata.normalize("NFC", caption or "")
    for kind, text in requirements:
        text = unicodedata.normalize("NFC", text)
        if kind.casefold() == "line":
            if text not in (line.strip() for line in caption.splitlines()):
                return False
        elif not re.search(r"(?<!\w)" + re.escape(text) + r"(?!\w)", caption):
            return False
    return True


_TOP = re.compile(r"\b(?:top|upper)\s+(\d{1,3})\s*%")
_FORBIDDEN = re.compile(
    r"\b(?:no (?:\w+ ){0,3}crop(?:ping)?|do not (?:use|crop)|never crop|"
    r"must (?:run in full|remain uncropped)|unmodified image|"
    r"(?:crop|cropping)[^.]{0,55}\b(?:rejected|revoked|prohibited|forbidden|not (?:allowed|approved|permitted)))\b"
)


def permitted_crop(terms):
    """A percentage is not permission. Conflicting or ambiguous terms block a crop."""
    text = " ".join(terms.casefold().split())
    if _FORBIDDEN.search(text):
        return None
    approvals = set()
    for clause in re.split(r"[.!?;]", text):
        found = _TOP.findall(clause)
        if not found:
            continue
        if re.search(
            r"\b(?:cleared render|signed placement crop|approved crop)\b", clause
        ) or re.search(
            r"\b(?:top|upper)\s+\d+%\s+crop (?:is )?(?:approved|permitted|authorized)\b", clause
        ):
            approvals.update(map(int, found))
    if len(approvals) == 1:
        pct = approvals.pop()
        if 0 < pct < 100:
            return pct
    return None


def words(s):
    return set(re.findall(r"[^\W_]+", (s or "").lower())) - STOP_WORDS


STOP_WORDS = frozenset(
    (
        "the",
        "a",
        "an",
        "with",
        "in",
        "of",
        "to",
        "and",
        "for",
        "is",
        "at",
        "it",
        "on",
        "by",
        "or",
        "this",
        "as",
    )
)
