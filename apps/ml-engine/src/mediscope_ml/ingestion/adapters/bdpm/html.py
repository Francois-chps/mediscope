"""Pure parsing helpers for BDPM SmPC HTML documents."""

import re
from datetime import date, datetime

from selectolax.lexbor import LexborHTMLParser

from mediscope_ml.ingestion.domain.model import SectionCode


def _cp1252_char(byte: int) -> str:
    try:
        return bytes([byte]).decode("cp1252")
    except UnicodeDecodeError:  # 5 bytes are undefined in cp1252: keep them as-is
        return chr(byte)


# Upstream text was cp1252 decoded as latin-1: U+0080-U+009F stand for cp1252 bytes.
_C1_TO_CP1252 = {code: _cp1252_char(code) for code in range(0x80, 0xA0)}
# Main anchors only: sub-anchors such as "Rcp_4_2_PosoAdmin_1" contain "_".
_MAIN_ANCHOR = re.compile(r'<[aA]\s[^>]*?name="(Rcp[A-Za-z]+)"')
_REVISION_DATE = re.compile(r'class="DateNotif"[^>]*>.*?(\d{2}/\d{2}/\d{4})', re.DOTALL)
_NAME_ANCHOR = re.compile(r'<[aA]\s[^>]*?name="RcpDenomination"')
_NAME_HEADING = re.compile(r"1\.\s*D[ÉE]NOMINATION DU M[ÉE]DICAMENT", re.IGNORECASE)
_TEXT_BLOCKS = "p, h1, h2, h3, h4, h5, h6"

ANCHOR_TO_SECTION: dict[str, SectionCode] = {
    # Modern and legacy anchor families (see ADR-002)
    "RcpIndicTherap": SectionCode.INDICATIONS,
    "RcpPosoAdmin": SectionCode.POSOLOGY,
    "RcpContreindications": SectionCode.CONTRAINDICATIONS,
    "RcpContreIndic": SectionCode.CONTRAINDICATIONS,
    "RcpMisesEnGarde": SectionCode.WARNINGS,
    "RcpInteractionsMed": SectionCode.INTERACTIONS,
    "RcpInteractions": SectionCode.INTERACTIONS,
    "RcpFertGrossAllait": SectionCode.PREGNANCY,
    "RcpGrossAllait": SectionCode.PREGNANCY,
    "RcpConduite": SectionCode.DRIVING,
    "RcpEffetsIndesirables": SectionCode.ADVERSE_EFFECTS,
    "RcpSurdosage": SectionCode.OVERDOSE,
}


# Older SmPCs use an earlier heading (~0.5% of sections in the 2022 export)
_LEGACY_HEADINGS: dict[SectionCode, tuple[str, ...]] = {
    SectionCode.PREGNANCY: ("Grossesse et allaitement",),
}


def _section_start(code: SectionCode) -> re.Pattern[str]:
    """Section number, then its heading if known (any case, either apostrophe)."""
    headings = "|".join(
        r"\s+".join(re.escape(word).replace("'", "['’]") for word in heading.split())
        for heading in (code.heading, *_LEGACY_HEADINGS.get(code, ()))
    )
    return re.compile(
        rf"{re.escape(code.value)}\.\s*(?:(?:{headings})(?!\w)\s*[.:]?\s*)?",
        re.IGNORECASE,
    )


_SECTION_STARTS = {
    code: _section_start(code) for code in set(ANCHOR_TO_SECTION.values())
}


def fix_mojibake(html: str) -> str:
    return html.translate(_C1_TO_CP1252)


def parse_revision_date(html: str) -> date | None:
    match = _REVISION_DATE.search(html)
    return datetime.strptime(match[1], "%d/%m/%Y").date() if match else None


def parse_drug_name(html: str) -> str | None:
    """First text block after the section 1 heading.

    A few documents lack the RcpDenomination anchor: the heading text is used instead.
    Only the first block is kept, so boxed warnings placed after the name are ignored.
    """
    start = _NAME_ANCHOR.search(html) or _NAME_HEADING.search(html)
    if start is None:
        return None
    following = _MAIN_ANCHOR.search(html, start.end())
    end = following.start() if following else len(html)
    for block in LexborHTMLParser(html[start.start() : end]).css(_TEXT_BLOCKS):
        text = " ".join(block.text(separator=" ").split())
        if text and not _NAME_HEADING.match(text):
            return text
    return None


def split_sections(html: str) -> dict[SectionCode, str]:
    """Cut the document at every main anchor and keep mapped, well-placed sections.

    Every main anchor bounds the previous section, even unmapped ones
    (e.g. RcpDonneesPharmaceutiques), so 4.9 never spills into 5.
    An anchor whose text does not start with its section number is misplaced and ignored.
    The number and heading are removed (chunks add them back, see `Chunk.text_to_embed`);
    a section with nothing after its heading is dropped.
    """
    anchors = list(_MAIN_ANCHOR.finditer(html))
    if not anchors:
        return {}
    ends = [anchor.start() for anchor in anchors[1:]] + [len(html)]
    sections: dict[SectionCode, str] = {}
    for anchor, end in zip(anchors, ends, strict=True):
        code = ANCHOR_TO_SECTION.get(anchor[1])
        if code is None or code in sections:
            continue
        text = html_to_text(html[anchor.start() : end])
        start = _SECTION_STARTS[code].match(text)
        if start is not None and start.end() < len(text):
            sections[code] = text[start.end() :]
    return sections


def html_to_text(fragment: str) -> str:
    return " ".join(LexborHTMLParser(fragment).text(separator=" ").split())
